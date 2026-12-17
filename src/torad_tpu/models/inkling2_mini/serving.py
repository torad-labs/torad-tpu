"""Production 4-chip TPU serving adapter for Inkling 2 Mini (`MiniLiveTPUEngine`).

Implements Inkling 2 Small's `LiveTPUv3Engine` serving contract over `MiniTP4Engine`
(with fused 3-layer DSpark MTP speculative decoding and 1024-token prefix KV page reuse)
so Mini runs directly on Small's `LiveTPUv3Scheduler`, `build_v3_app` (OpenAI + Anthropic
JSON/SSE endpoints, tool calling, reasoning parser), `BackgroundShapeWarmer`,
`SchedulerHangWatchdogV3`, `NumericalCanaryV3`, and `scripts/serve.py`
with zero code duplication.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from torad_tpu.models.inkling2_mini.spec import (
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_KV_DIM,
    MTP_DRAFT_DEPTH,
    NUM_GLOBAL_VISITS,
    NUM_LOCAL_VISITS,
    NUM_VISITS,
    PAGE_SIZE,
    SLIDING_WINDOW_SIZE,
    V5P_NUM_CHIPS,
)
from torad_tpu.cache.paging.allocation import (
    KVPagePoolExhausted,
    compute_rolling_prefill_reserved_pages,
)
from torad_tpu.cache.prefix.inspection import plan_prefix_replay_and_snapshot_targets
from torad_tpu.engine.interface import Capacity
from torad_tpu.engine.pipeline import (
    PipelineBatchSignature,
    make_batch_signature,
)
from torad_tpu.cache.paging.chunks import plan_next_prefill_chunk
from torad_tpu.cache.prefix.pages import (
    PrefixCacheEntry,
    compute_page_hashes,
)
from torad_tpu.engine.compilation.shapes import (
    DECODE_BATCH_BUCKETS,
    decode_sampling_mode,
)
from torad_tpu.config.speculation import (
    DEFAULT_BATCH_DRAFT_DEPTHS,
    resolve_draft_k_for_batch,
)

_LOGGER = logging.getLogger(__name__)

MINI_DEFAULT_MODEL_ID: str = "inkling-2-mini"
MINI_KV_MODES: tuple[str, ...] = ("int8", "bf16")
MINI_PRIMARY_PREFILL_CHUNK: int = 2048
_DEFAULT_MINI_PAGES_FALLBACK: int = 1280


def is_mini_model_source(model_source: str | None) -> bool:
    """Detect whether `--model` points at an Inkling 2 Mini checkpoint (no JAX import)."""
    if not model_source:
        return False
    raw = str(model_source).strip()
    if not raw:
        return False
    low = raw.lower().rstrip("/")
    if low.endswith(".gguf"):
        return False

    # 1. Inspect local `config.json` when available (authoritative check).
    if not low.startswith(("http://", "https://", "gs://", "s3://")):
        p = Path(raw).expanduser()
        cfg_candidates: list[Path] = []
        if p.is_dir():
            cfg_candidates.append(p / "config.json")
        elif p.is_file():
            if p.name == "config.json":
                cfg_candidates.append(p)
            elif p.suffix.lower() == ".safetensors":
                cfg_candidates.append(p.parent / "config.json")
        for cfg_path in cfg_candidates:
            if cfg_path.is_file():
                try:
                    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping):
                        tc = doc.get("text_config")
                        if isinstance(tc, Mapping) and tc.get("model_type") == "inkling2_loop_text":
                            return True
                        return doc.get("model_type") == "inkling2_loop_text"
                except (OSError, ValueError, TypeError):
                    _LOGGER.debug("Ignoring unreadable config.json at %s", cfg_path)

    # 2. Remote URL / HF repo shorthand heuristic (`thinkingmachines/Inkling-2-Mini...`).
    path_no_q = low.split("?", 1)[0].split("@", 1)[0]
    return any(tok in path_no_q for tok in ("inkling-2-mini", "inkling2-mini", "inkling2_mini"))


def _sample_from_logits_host(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Sample one next token from FP32 `(V,)` logits with greedy, full-vocab, or top-p."""
    lf = np.asarray(logits, dtype=np.float32)
    if float(temperature) <= 1e-5:
        return int(np.argmax(lf))
    inv_t = 1.0 / float(temperature)
    shifted = (lf - float(np.max(lf))) * inv_t
    probs = np.exp(shifted)
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        return int(np.argmax(lf))
    probs /= total
    tp = float(top_p)
    if tp < 0.9999:
        k_top = min(256, int(probs.shape[0]))
        idx = np.argpartition(-probs, k_top - 1)[:k_top]
        idx = idx[np.argsort(-probs[idx])]
        p_sub = probs[idx]
        p_sub = p_sub / max(float(np.sum(p_sub)), 1e-12)
        cdf_excl = np.cumsum(p_sub) - p_sub
        keep = (cdf_excl < tp) | (np.arange(k_top) == 0)
        p_sub = np.where(keep, p_sub, 0.0)
        p_sub = p_sub / max(float(np.sum(p_sub)), 1e-12)
        pick = int(rng.choice(k_top, p=p_sub))
        return int(idx[pick])
    return int(rng.choice(int(probs.shape[0]), p=probs))


def recommend_mini_global_kv_pages(
    devices: Sequence[Any],
    *,
    max_slots: int = 32,
    has_dspark: bool = True,
    kv_mode: str = "int8",
    reserve_xla_gib: float = 6.0,
    fallback_pages: int = _DEFAULT_MINI_PAGES_FALLBACK,
    max_pages_cap: int = 8192,
) -> int:
    """Auto-size Mini's 1024-token global KV page pool from free HBM on chip 0."""
    elem_bytes = 2.0 if kv_mode == "bf16" else 1.0
    # Per-chip global KV page bytes:
    # Target: 8 visits * 2 (K+V) * 2 heads * 1024 * 128 * elem_bytes + 8 * 2 * 2 * 1024 * 2 (bf16 scales)
    target_page_bytes = (
        NUM_GLOBAL_VISITS * 2 * KV_HEADS_PER_CHIP * PAGE_SIZE * HEAD_DIM * elem_bytes
        + NUM_GLOBAL_VISITS * 2 * KV_HEADS_PER_CHIP * PAGE_SIZE * 2.0
    )
    # DSpark global layer 1 (always INT8): 1 * 2 * 2 * 1024 * 128 * 1 + scales
    dspark_page_bytes = (
        (2 * KV_HEADS_PER_CHIP * PAGE_SIZE * HEAD_DIM * 1.0 + 2 * KV_HEADS_PER_CHIP * PAGE_SIZE * 2.0)
        if has_dspark
        else 0.0
    )
    bytes_per_page = target_page_bytes + dspark_page_bytes

    # Fixed per-chip slot-resident buffers (target SWA rings + ShortConv + DSpark SWA rings).
    swa_bytes = (
        NUM_LOCAL_VISITS * max_slots * 2 * KV_HEADS_PER_CHIP * SLIDING_WINDOW_SIZE * HEAD_DIM * elem_bytes
        + NUM_LOCAL_VISITS * max_slots * 2 * KV_HEADS_PER_CHIP * SLIDING_WINDOW_SIZE * 2.0
    )
    conv_bytes = NUM_VISITS * max_slots * 4 * (2 * LOCAL_KV_DIM + 2 * HIDDEN_SIZE) * 2.0
    dspark_swa_bytes = (
        (2 * max_slots * 2 * KV_HEADS_PER_CHIP * SLIDING_WINDOW_SIZE * HEAD_DIM * 2.0)
        if has_dspark
        else 0.0
    )
    fixed_slot_bytes = swa_bytes + conv_bytes + dspark_swa_bytes

    try:
        stats = devices[0].memory_stats() if devices else None
    except (RuntimeError, AttributeError):
        stats = None
    if not isinstance(stats, Mapping):
        return int(fallback_pages)
    bytes_limit = int(stats.get("bytes_limit") or 0)
    bytes_in_use = int(stats.get("bytes_in_use") or 0)
    if bytes_limit <= 0:
        return int(fallback_pages)
    avail = bytes_limit - bytes_in_use - int(reserve_xla_gib * (1024**3)) - int(fixed_slot_bytes)
    if avail <= int(bytes_per_page * 64):
        return max(64, int(fallback_pages))
    pages = int(avail // bytes_per_page)
    # Round down to multiple of 64 pages and cap cleanly.
    pages = max(64, min(int(max_pages_cap), (pages // 64) * 64))
    return pages


@dataclass
class MiniLiveSession:
    """Active serving session state matching Small's `LiveSession` fields read by `LiveTPUv3Scheduler`."""

    session_id: str
    slot_id: int
    page_table: list[int] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_pos: int = 0
    dspark_pos: int = 0
    tenant_id: str = "default"
    prompt_token_count: int = 0
    grammar_observed_count: int = 0
    prefix_cached_tokens: int = 0
    prefix_cache_hit: bool = False
    snapshot_target_pages: frozenset[int] = frozenset()
    vision_spans: tuple[Any, ...] = ()
    pending_tier2_hashes: tuple[bytes, ...] = ()
    precomputed_page_hashes: tuple[bytes, ...] = ()
    last_saved_boundary_pages: int = 0
    last_snapshot_committed_page: int = 0


@dataclass
class _MiniPrefixEntry:
    terminal_hash: bytes
    page_hashes: tuple[bytes, ...]
    phys_pages: tuple[int, ...]
    snapshot: Any  # MiniSlotBoundarySnapshot
    pinned: bool = False
    tenant_id: str = "default"


class MiniPrefixCacheView:
    """Thread-safe `V3PagePrefixCache`-compatible read view over `MiniLiveTPUEngine` prefix entries.

    Exposes `page_size`, `max_snapshots`, `max_snapshot_bytes`, `evictable_page_count`,
    `_lock`, `_entries` (`dict[bytes, PrefixCacheEntry]`), and `get_entry(page_hash)` so
    `LiveTPUv3Scheduler`, `PrefixAwareAdmissionControllerV3`, `KVCacheTopologyInspectorV3`,
    and offline batch admission classify warm follow-ups and evictable HBM pages accurately.
    """

    def __init__(
        self,
        *,
        page_size: int = PAGE_SIZE,
        max_snapshots: int = 32,
        max_snapshot_bytes: int = 16 * 1024**3,
    ) -> None:
        self.page_size: int = int(page_size)
        self.max_snapshots: int = int(max_snapshots)
        self.max_snapshot_bytes: int = int(max_snapshot_bytes)
        self._lock = threading.Lock()
        self._entries: dict[bytes, PrefixCacheEntry] = {}
        self._evictable_page_count: int = 0

    @property
    def evictable_page_count(self) -> int:
        with self._lock:
            return int(self._evictable_page_count)

    def get_entry(self, page_hash: bytes) -> PrefixCacheEntry | None:
        with self._lock:
            return self._entries.get(page_hash)

    def estimate_parked_match_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Read-only lookup returning longest aligned snapshot match strictly `< len(prompt_tokens)`."""
        n = len(prompt_tokens)
        if n <= 1:
            return 0
        max_match_pages = (n - 1) // self.page_size
        if max_match_pages <= 0:
            return 0
        with self._lock:
            if not self._entries:
                return 0
            entries = dict(self._entries)
        if precomputed_hashes is not None and len(precomputed_hashes) >= max_match_pages:
            hashes: Sequence[bytes] = precomputed_hashes[:max_match_pages]
        else:
            hashes = compute_page_hashes(
                list(prompt_tokens[: max_match_pages * self.page_size]),
                page_size=self.page_size,
            )
        for pi in range(len(hashes) - 1, -1, -1):
            node = entries.get(hashes[pi])
            if node is not None and node.snapshot is not None:
                # Verify unbroken ancestor hash chain to page 0.
                cur: PrefixCacheEntry | None = node
                ok = True
                for anc_i in range(pi, -1, -1):
                    if cur is None or cur.page_hash != hashes[anc_i]:
                        ok = False
                        break
                    cur = entries.get(cur.parent_hash) if cur.parent_hash is not None else None
                if ok and cur is None:
                    return (pi + 1) * self.page_size
        return 0


class MiniLiveTPUEngine:
    """Small-compatible serving engine wrapper around 4-chip `MiniTP4Engine` + fused DSpark MTP."""

    BATCH_BUCKETS: tuple[int, ...] = DECODE_BATCH_BUCKETS
    PREFILL_CHUNKS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048)

    def __init__(
        self,
        tp4_engine: Any,  # MiniTP4Engine
        *,
        max_context: int = 442_368,
        draft_depth: int = MTP_DRAFT_DEPTH,
        batch_draft_depths: Mapping[int, int] | None = None,
        stop_token_ids: Sequence[int] | None = None,
        host_kv_budget_bytes: int = 16 * 1024**3,
        use_prefix_cache: bool = True,
    ) -> None:
        self.tp4 = tp4_engine
        self.mesh = tp4_engine.mesh
        self.devices = list(tp4_engine.mesh.devices.flat)
        self.num_chips: int = len(self.devices)
        self.max_slots: int = int(tp4_engine.max_slots)
        self.max_context: int = int(max_context)
        self.global_kv_pages: int = int(tp4_engine.num_phys_pages)
        self.kv_mode: str = str(tp4_engine.kv_mode)
        self.dspark_weights = tp4_engine.dspark_weights
        self.dkv = tp4_engine.dkv
        self.draft_depth: int = int(draft_depth) if tp4_engine.has_dspark else 0
        self.batch_draft_depths: dict[int, int] = dict(
            DEFAULT_BATCH_DRAFT_DEPTHS if batch_draft_depths is None else batch_draft_depths
        )
        if stop_token_ids is not None:
            tp4_engine.stop_token_ids = tuple(sorted({int(t) for t in stop_token_ids}))
        self.stop_token_ids: tuple[int, ...] = tuple(tp4_engine.stop_token_ids)
        self.supports_stochastic_dspark: bool = True
        self.manifest_sha256: str = ""
        self.tokenizer_sha256: str = ""

        self.sessions: dict[str, MiniLiveSession] = {}
        self.dspark_steps: int = 0
        self.dspark_accepted_total: int = 0
        self.total_prefill_tokens: int = 0
        self.total_decode_tokens: int = 0
        self.peak_resident: int = 0
        self._dspark_bucket_telemetry: dict[int, dict[str, Any]] = {}

        self._exec_lock = threading.RLock()
        self._compile_lock = threading.RLock()
        self._compile_cond = threading.Condition(self._compile_lock)
        self._warmup_waves: int = 0
        self._compiles_in_flight: int = 0
        self._compile_quiesce_waiters: int = 0
        self._plain_sig_dispatch: OrderedDict[PipelineBatchSignature, tuple[str, int, int, str]] = OrderedDict()
        self._dspark_sig_dispatch: OrderedDict[PipelineBatchSignature, tuple[int, int, str]] = OrderedDict()
        self._dspark_dispatch_ts: dict[int, deque[float]] = {}
        self._rng = np.random.default_rng(20261213)
        self._cached_hbm_gib: float = 0.0
        self._last_hbm_refresh: float = 0.0
        self._canary_hook: Callable[..., Any] | None = None
        self.maybe_refresh_cached_hbm(min_interval_s=0.0)

        # Prefix cache (1024-token aligned global KV pages + host boundary snapshots).
        self._use_prefix_cache: bool = bool(use_prefix_cache)
        self._prefix_entries: OrderedDict[bytes, _MiniPrefixEntry] = OrderedDict()
        # Roughly ~96 MiB/snapshot in int8 (180 MiB in bf16); bound count cleanly by host RAM budget.
        snap_est_bytes = 180 * 1024 * 1024 if self.kv_mode == "bf16" else 96 * 1024 * 1024
        self._max_prefix_snapshots: int = max(4, min(256, int(host_kv_budget_bytes // snap_est_bytes)))
        self._host_kv_budget_bytes: int = max(1, int(host_kv_budget_bytes))
        self.prefix_cache: MiniPrefixCacheView | None = (
            MiniPrefixCacheView(
                page_size=PAGE_SIZE,
                max_snapshots=self._max_prefix_snapshots,
                max_snapshot_bytes=self._host_kv_budget_bytes,
            )
            if self._use_prefix_cache
            else None
        )
        # (entries, pinned entries, unique cached pages), republished by `_sync_prefix_cache_view`.
        self._prefix_stats_view: tuple[int, int, int] = (0, 0, 0)
        self._prefix_hits: int = 0
        self._prefix_misses: int = 0
        self._prefix_saved_tokens: int = 0

    @property
    def global_kv_mode(self) -> str:
        return self.kv_mode

    @property
    def _free_pages(self) -> list[int]:
        return self.tp4._free_pages

    # ------------------------------------------------------------------
    # Batch Draft Depth & Telemetry
    # ------------------------------------------------------------------
    def draft_k_for_batch(self, batch_size: int) -> int:
        if not self.tp4.has_dspark or self.draft_depth <= 0:
            return 0
        k = resolve_draft_k_for_batch(
            int(batch_size),
            max_draft_depth=self.draft_depth,
            batch_draft_depths=self.batch_draft_depths,
        )
        return max(1, min(7, int(k), self.draft_depth))

    def verify_q_for_batch(self, batch_size: int) -> int:
        return 1 + self.draft_k_for_batch(batch_size)

    def dspark_bucket_stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for b_pad in sorted(self._dspark_bucket_telemetry):
            rec = self._dspark_bucket_telemetry[b_pad]
            steps = max(1, int(rec["steps"]))
            rows = max(1, int(rec["rows"]))
            acc = int(rec["accepted_tokens"])
            em = int(rec["emitted_tokens"])
            tot_ms = float(rec["total_step_ms"])
            out[str(b_pad)] = {
                "draft_k": int(rec["draft_k"]),
                "draft_depth": int(rec["draft_k"]),
                "occupied_rows": {
                    key.removeprefix("occupied_"): int(val)
                    for key, val in rec.copy().items()
                    if key.startswith("occupied_")
                },
                "steps": int(rec["steps"]),
                "accepted_tokens": acc,
                "emitted_tokens": em,
                "mean_accepted": round(acc / rows, 4),
                "mean_emitted": round(em / rows, 4),
                "avg_accepted_per_step": round(em / rows, 3),
                "mean_step_ms": round(tot_ms / steps, 3),
            }
        return out

    def cached_chip0_hbm_gib(self) -> float:
        return float(self._cached_hbm_gib)

    def maybe_refresh_cached_hbm(self, *, min_interval_s: float = 2.0) -> float:
        now = time.monotonic()
        if (now - self._last_hbm_refresh) < float(min_interval_s) and self._last_hbm_refresh > 0.0:
            return float(self._cached_hbm_gib)
        self._last_hbm_refresh = now
        try:
            stats = self.devices[0].memory_stats() if self.devices else None
            if isinstance(stats, Mapping) and stats.get("bytes_in_use"):
                self._cached_hbm_gib = float(stats["bytes_in_use"]) / float(1024**3)
        except (RuntimeError, AttributeError):
            _LOGGER.debug("memory_stats unavailable on device 0")
        return float(self._cached_hbm_gib)

    def wait_until_idle(self) -> None:
        """Block until every program already dispatched has finished on device.

        `prefill_chunk` returns before the device finishes. The scheduler calls this after an
        incomplete prefill slice so the slice's device time is charged to prefill; without the
        barrier that time lands in the next decode step and `PrefillStormGuard` never caps prefill.
        """
        import jax

        with self._exec_lock:
            dkv = getattr(self.tp4, "dkv", None)
            jax.block_until_ready((self.tp4.kv, dkv) if dkv is not None else (self.tp4.kv,))

    @property
    def compiling(self) -> bool:
        return False

    @property
    def async_snapshots(self) -> bool:
        return False

    @property
    def has_pending_snapshots(self) -> bool:
        return False

    def snapshot_pending(self, page_hash: bytes) -> bool:
        return False

    def cache_progress(self) -> tuple[int, int]:
        return (0, 0)

    def drain_async_reclaims(self) -> int:
        return 0

    def close(self) -> None:
        return None

    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
        return compute_rolling_prefill_reserved_pages(
            self.sessions,
            page_size=PAGE_SIZE,
            exclude_session_id=exclude_session_id,
            use_rolling_window=False,
        )

    def uses_adaptive_verify(self) -> bool:
        return False

    def maybe_enforce_memory_pressure(self) -> object:
        return None

    def can_coalesce_prefill_sessions(self, session_ids: Sequence[str]) -> bool:
        return False

    def prefill_batched_chunks(
        self,
        session_ids: Sequence[str],
        *,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[tuple[int, int | None]]:
        temps = list(temperatures) if temperatures is not None else [0.0] * len(session_ids)
        tps = list(top_ps) if top_ps is not None else [0.95] * len(session_ids)
        return [
            self.prefill_one_chunk(sid, temperature=float(t), top_p=float(tp))
            for sid, t, tp in zip(session_ids, temps, tps)
        ]

    def resolve_warm_decode_bucket(
        self,
        active_sess: Sequence[Any],
        stochastic_mode: str,
        *,
        plain: bool,
    ) -> int:
        return self._resolve_decode_bucket(
            max(1, len(active_sess)),
            dspark=(not plain and self.dspark_weights is not None and self.draft_depth > 0),
            stochastic_mode=stochastic_mode,
        )

    @property
    def free_slot_count(self) -> int:
        with self._exec_lock:
            return self.tp4.free_slot_count()

    @property
    def free_unpinned_page_count(self) -> int:
        with self._exec_lock:
            return self.tp4.free_page_count()

    @property
    def free_page_count(self) -> int:
        with self._exec_lock:
            evictable = self.prefix_cache.evictable_page_count if self.prefix_cache is not None else 0
            return self.tp4.free_page_count() + evictable

    def capacity(self) -> Capacity:
        """Read counters only. Never synchronize the accelerator from HTTP."""
        evictable = self.prefix_cache.evictable_page_count if self.prefix_cache is not None else 0
        return Capacity(
            free_slots=max(0, self.max_slots - len(self.sessions)),
            free_pages=len(self.tp4._free_pages),
            total_pages=self.global_kv_pages,
            evictable_pages=evictable,
        )

    def set_numerical_canary_hook(self, hook: Callable[..., Any] | None) -> None:
        self._canary_hook = hook

    # ------------------------------------------------------------------
    # Prefix Cache Management (1024-Token Aligned Global Pages + Boundary Snapshots)
    # ------------------------------------------------------------------
    def _sync_prefix_cache_view(self) -> None:
        self._prefix_stats_view = (
            len(self._prefix_entries),
            sum(1 for e in self._prefix_entries.values() if e.pinned),
            len({p for e in self._prefix_entries.values() for p in e.phys_pages}),
        )
        if self.prefix_cache is None:
            return
        if not self._prefix_entries:
            with self.prefix_cache._lock:
                self.prefix_cache._entries = {}
                self.prefix_cache._evictable_page_count = 0
            return

        unpinned_refs: dict[int, int] = {}
        for entry in self._prefix_entries.values():
            if not entry.pinned:
                for p in entry.phys_pages:
                    unpinned_refs[p] = unpinned_refs.get(p, 0) + 1

        page_rc = self.tp4._page_refcount
        evictable_phys = {
            p for p, u_cnt in unpinned_refs.items() if u_cnt > 0 and page_rc.get(p, 0) == u_cnt
        }

        nodes: dict[bytes, PrefixCacheEntry] = {}
        now = time.monotonic()
        for entry in self._prefix_entries.values():
            n_p = len(entry.page_hashes)
            for idx in range(n_p):
                h = entry.page_hashes[idx]
                parent_h = None if idx == 0 else entry.page_hashes[idx - 1]
                phys_p = int(entry.phys_pages[idx])
                active_refs = max(0, int(page_rc.get(phys_p, 0)) - unpinned_refs.get(phys_p, 0))
                node = nodes.get(h)
                if node is None:
                    node = PrefixCacheEntry(
                        page_hash=h,
                        phys_page=phys_p,
                        refcount=active_refs,
                        last_access=now,
                        parent_hash=parent_h,
                        snapshot=(entry.snapshot if idx == n_p - 1 else None),
                    )
                    nodes[h] = node
                else:
                    node.phys_page = phys_p
                    node.refcount = active_refs
                    node.last_access = now
                    if idx == n_p - 1:
                        node.snapshot = entry.snapshot
                if parent_h is not None:
                    parent_node = nodes.get(parent_h)
                    if parent_node is not None:
                        parent_node.children.add(h)

        with self.prefix_cache._lock:
            self.prefix_cache._entries = nodes
            self.prefix_cache._evictable_page_count = len(evictable_phys)

    def _evict_prefix_entries_for_pages(self, needed_free_pages: int) -> None:
        if not self._prefix_entries:
            return
        evicted_any = False
        while self.tp4.free_page_count() < needed_free_pages:
            evict_key = None
            for k, entry in self._prefix_entries.items():
                if not entry.pinned:
                    evict_key = k
                    break
            if evict_key is None:
                break
            entry = self._prefix_entries.pop(evict_key)
            self.tp4.unpin_pages(entry.phys_pages)
            evicted_any = True
        if evicted_any:
            self._sync_prefix_cache_view()

    def _evict_prefix_entries_for_count(self) -> None:
        evicted_any = False
        while len(self._prefix_entries) > self._max_prefix_snapshots:
            evict_key = None
            for k, entry in self._prefix_entries.items():
                if not entry.pinned:
                    evict_key = k
                    break
            if evict_key is None:
                break
            entry = self._prefix_entries.pop(evict_key)
            self.tp4.unpin_pages(entry.phys_pages)
            evicted_any = True
        if evicted_any:
            self._sync_prefix_cache_view()

    def _save_aligned_prefix_boundary(
        self,
        sess: MiniLiveSession,
        token_prefix: Sequence[int],
        *,
        pinned: bool = False,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> bytes | None:
        if not self._use_prefix_cache:
            return None
        pos = self.tp4.slot_position(sess.slot_id)
        if pos <= 0 or (pos % PAGE_SIZE) != 0:
            return None
        n_pages = pos // PAGE_SIZE
        if len(token_prefix) < pos:
            return None
        if precomputed_hashes is not None and len(precomputed_hashes) >= n_pages:
            hashes = tuple(precomputed_hashes[:n_pages])
        else:
            hashes = tuple(compute_page_hashes(list(token_prefix[:pos]), page_size=PAGE_SIZE))
        if len(hashes) != n_pages:
            return None
        term_h = hashes[-1]
        existing = self._prefix_entries.get(term_h)
        if existing is not None:
            if pinned and not existing.pinned:
                existing.pinned = True
                self._sync_prefix_cache_view()
            self._prefix_entries.move_to_end(term_h)
            sess.last_saved_boundary_pages = max(sess.last_saved_boundary_pages, n_pages)
            sess.last_snapshot_committed_page = max(sess.last_snapshot_committed_page, n_pages)
            return term_h

        phys_pages = tuple(self.tp4.slot_pages(sess.slot_id)[:n_pages])
        if len(phys_pages) != n_pages:
            return None
        snap = self.tp4.extract_slot_snapshot(sess.slot_id)
        self.tp4.pin_pages(phys_pages)
        self._prefix_entries[term_h] = _MiniPrefixEntry(
            terminal_hash=term_h,
            page_hashes=hashes,
            phys_pages=phys_pages,
            snapshot=snap,
            pinned=pinned,
            tenant_id=sess.tenant_id,
        )
        self._evict_prefix_entries_for_count()
        self._sync_prefix_cache_view()
        sess.last_saved_boundary_pages = max(sess.last_saved_boundary_pages, n_pages)
        sess.last_snapshot_committed_page = max(sess.last_snapshot_committed_page, n_pages)
        return term_h

    def clear_idle_prefix_cache(self) -> list[int]:
        with self._exec_lock:
            freed: list[int] = []
            for k in list(self._prefix_entries.keys()):
                entry = self._prefix_entries[k]
                if entry.pinned:
                    continue
                self._prefix_entries.pop(k)
                before = set(self.tp4._free_pages)
                self.tp4.unpin_pages(entry.phys_pages)
                after = set(self.tp4._free_pages)
                freed.extend(sorted(after - before))
            self._sync_prefix_cache_view()
            return freed

    def prefix_cache_stats(self, *, flush: bool = False) -> dict[str, Any]:
        """Lock-free: `/metrics` calls this while a prefill or decode step holds `_exec_lock`."""
        del flush
        entries, pinned, cached_pages = self._prefix_stats_view
        hits, misses, saved = self._prefix_hits, self._prefix_misses, self._prefix_saved_tokens
        return {
            "enabled": self._use_prefix_cache,
            "entries": entries,
            "pinned_entries": pinned,
            "cached_pages": cached_pages,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / max(1, hits + misses), 4),
            "matched_tokens": saved,
            "saved_prefill_tokens": saved,
        }

    def pin_system_prompt_tokens(self, token_ids: list[int], *, name: str = "system") -> bytes:
        """Prefill and pin aligned 1024-token prefix pages of a shared system prompt in HBM."""
        aligned_len = (len(token_ids) // PAGE_SIZE) * PAGE_SIZE
        if aligned_len <= 0:
            return b""
        sid = f"__pin_{name}_{uuid.uuid4().hex[:8]}__"
        with self._exec_lock:
            sess = self.open_session(sid)
            try:
                prefix = list(token_ids[:aligned_len])
                need_pages = aligned_len // PAGE_SIZE
                self._evict_prefix_entries_for_pages(need_pages)
                pf_max = MINI_PRIMARY_PREFILL_CHUNK if aligned_len >= MINI_PRIMARY_PREFILL_CHUNK else PAGE_SIZE
                self.tp4.prefill(
                    sess.slot_id,
                    prefix,
                    return_logits=self.tp4.is_prefill_warm(pf_max, True),
                    max_chunk=pf_max,
                )
                sess.page_table = self.tp4.slot_pages(sess.slot_id)
                term_h = self._save_aligned_prefix_boundary(sess, prefix, pinned=True)
                return term_h or b""
            finally:
                self.close_session(sid, commit_turn=False)

    # ------------------------------------------------------------------
    # Session Lifecycle & Chunked Prefill
    # ------------------------------------------------------------------
    def open_session(self, session_id: str) -> MiniLiveSession:
        with self._exec_lock:
            if session_id in self.sessions:
                raise ValueError(f"Session {session_id!r} is already open")
            slot_id = self.tp4.allocate_slot()
            sess = MiniLiveSession(session_id=session_id, slot_id=slot_id)
            self.sessions[session_id] = sess
            self.peak_resident = max(self.peak_resident, len(self.sessions))
            return sess

    def close_session(self, session_id: str, *, commit_turn: bool = True, **kwargs: Any) -> None:
        del kwargs
        with self._exec_lock:
            sess = self.sessions.pop(session_id, None)
            if sess is None:
                return
            if commit_turn and self._use_prefix_cache:
                pos = self.tp4.slot_position(sess.slot_id)
                if pos > 0 and (pos % PAGE_SIZE) == 0 and len(sess.token_ids) >= pos:
                    try:
                        self._save_aligned_prefix_boundary(sess, sess.token_ids[:pos], pinned=False)
                    except (RuntimeError, ValueError) as exc:
                        _LOGGER.debug("Skipping prefix boundary commit on close for %s: %s", session_id, exc)
            self.tp4.free_slot(sess.slot_id)
            if self._prefix_entries:
                self._sync_prefix_cache_view()

    def begin_prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        tenant_id: str = "default",
        precomputed_hashes: Sequence[bytes] | None = None,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
    ) -> MiniLiveSession:
        """Open a session, attach any cached 1024-token prefix snapshot, and prepare chunked prefill."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if len(prompt_tokens) > self.max_context:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds max_context={self.max_context}")
        if vision_spans:
            raise ValueError("Inkling 2 Mini text-only serving engine does not support vision_spans yet")

        with self._exec_lock:
            sess = self.open_session(session_id)
            try:
                sess.tenant_id = (tenant_id or "default").strip() or "default"
                sess.prompt_token_count = len(prompt_tokens)
                sess.grammar_observed_count = len(prompt_tokens)
                sess.prefill_tokens = list(prompt_tokens)

                # Match deepest cached aligned boundary strictly < len(prompt_tokens) so at least 1 token runs,
                # and compute `<= 2` branch-point / final-page snapshot targets via Small's planner.
                max_match_pages = (len(prompt_tokens) - 1) // PAGE_SIZE
                if self._use_prefix_cache and self.prefix_cache is not None:
                    replay_plan = plan_prefix_replay_and_snapshot_targets(
                        self.prefix_cache,
                        prompt_tokens,
                        page_size=PAGE_SIZE,
                        precomputed_hashes=precomputed_hashes,
                    )
                    sess.precomputed_page_hashes = tuple(replay_plan.page_hashes)
                    sess.snapshot_target_pages = replay_plan.snapshot_target_pages

                    if max_match_pages > 0:
                        hashes = list(sess.precomputed_page_hashes[:max_match_pages])
                        matched_entry: _MiniPrefixEntry | None = None
                        for pi in range(len(hashes) - 1, -1, -1):
                            cand = self._prefix_entries.get(hashes[pi])
                            if cand is not None and cand.page_hashes == tuple(hashes[: pi + 1]):
                                matched_entry = cand
                                break
                        if matched_entry is not None:
                            self._prefix_entries.move_to_end(matched_entry.terminal_hash)
                            self.tp4.restore_slot_snapshot(
                                sess.slot_id, matched_entry.snapshot, matched_entry.phys_pages
                            )
                            matched_toks = int(matched_entry.snapshot.position)
                            sess.prefill_pos = matched_toks
                            sess.dspark_pos = matched_toks
                            sess.prefix_cached_tokens = matched_toks
                            sess.prefix_cache_hit = True
                            n_mp = len(matched_entry.phys_pages)
                            sess.last_saved_boundary_pages = n_mp
                            sess.last_snapshot_committed_page = n_mp
                            sess.page_table = self.tp4.slot_pages(sess.slot_id)
                            self._prefix_hits += 1
                            self._prefix_saved_tokens += matched_toks
                            self._sync_prefix_cache_view()
                        else:
                            self._prefix_misses += 1

                # Ensure room for remaining suffix pages (evicting idle unpinned prefix cache if needed).
                total_pages = (len(prompt_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
                need_new = max(0, total_pages - len(sess.page_table))
                if need_new > 0:
                    self._evict_prefix_entries_for_pages(need_new)
                return sess
            except Exception:
                self.close_session(session_id, commit_turn=False)
                raise

    def _choose_warm_prefill_bucket(self, n_valid: int, planned: int) -> int:
        # On TPU or when 1024 is warmed, pad into the smallest warmed bucket >= n_valid to avoid live compiles.
        warm_ge = [
            b for b in self.PREFILL_CHUNKS
            if b >= n_valid and self.tp4.is_prefill_warm(b, True)
        ]
        if warm_ge:
            return min(warm_ge)
        return planned

    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> tuple[int, int | None]:
        """Run ONE prefill chunk (`<= 2048` tokens); returns `(chunk_tokens, first_token_or_None)`."""
        with self._exec_lock:
            sess = self.sessions[session_id]
            total = len(sess.prefill_tokens)
            pos = sess.prefill_pos
            if pos >= total:
                raise RuntimeError(f"Session {session_id!r} has no remaining prefill tokens")

            step_buckets = self.PREFILL_CHUNKS
            if max_chunk_tokens is not None and max_chunk_tokens > 0:
                capped = tuple(b for b in step_buckets if b <= int(max_chunk_tokens))
                step_buckets = capped if capped else (min(step_buckets),)
            if self._use_prefix_cache and sess.snapshot_target_pages:
                next_targets = [
                    tp * PAGE_SIZE
                    for tp in sess.snapshot_target_pages
                    if pos < tp * PAGE_SIZE < total
                ]
                if next_targets:
                    dist = min(next_targets) - pos
                    le_t = tuple(b for b in step_buckets if b <= dist)
                    if le_t:
                        step_buckets = le_t

            n_valid, planned_bucket = plan_next_prefill_chunk(
                pos,
                total,
                page_size=PAGE_SIZE,
                buckets=step_buckets,
                align_to_page_boundary=self._use_prefix_cache,
            )
            bucket = self._choose_warm_prefill_bucket(n_valid, planned_bucket)
            need_pages = ((pos + n_valid + PAGE_SIZE - 1) // PAGE_SIZE) - len(sess.page_table)
            if need_pages > 0:
                self._evict_prefix_entries_for_pages(need_pages)

            chunk = sess.prefill_tokens[pos : pos + n_valid]
            is_last = (pos + n_valid) == total
            out = self.tp4.prefill_chunk(
                sess.slot_id,
                chunk,
                return_logits=(is_last or self.tp4.is_prefill_warm(bucket, True)),
                bucket_width=bucket,
                readout=is_last,
            )
            sess.prefill_pos = pos + n_valid
            sess.dspark_pos = sess.prefill_pos
            sess.page_table = self.tp4.slot_pages(sess.slot_id)
            self.total_prefill_tokens += n_valid

            # Save aligned 1024-token prefix snapshot at targeted shared boundaries or deepest prompt page.
            if self._use_prefix_cache and (sess.prefill_pos % PAGE_SIZE) == 0:
                cur_pages = sess.prefill_pos // PAGE_SIZE
                deepest_prompt_pages = (total - 1) // PAGE_SIZE
                if cur_pages in sess.snapshot_target_pages or cur_pages in (
                    deepest_prompt_pages,
                    max(1, deepest_prompt_pages - 1),
                ):
                    self._save_aligned_prefix_boundary(
                        sess,
                        sess.prefill_tokens,
                        pinned=False,
                        precomputed_hashes=sess.precomputed_page_hashes or None,
                    )

            if not is_last:
                return n_valid, None

            logits_np = np.asarray(out, dtype=np.float32)
            if self._canary_hook is not None and not np.all(np.isfinite(logits_np)):
                try:
                    self._canary_hook(f"non-finite prefill logits in session {session_id}")
                except RuntimeError as exc:
                    _LOGGER.warning("Canary hook raised for %s: %s", session_id, exc)
            first_tok = _sample_from_logits_host(
                logits_np, temperature=temperature, top_p=top_p, rng=self._rng,
            )
            sess.token_ids = list(sess.prefill_tokens)
            return n_valid, first_tok

    def prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> int:
        """Convenience full-prompt prefill matching Small's `engine.prefill(...) -> first_tok`."""
        self.begin_prefill(session_id, prompt_tokens)
        first_tok: int | None = None
        while first_tok is None:
            _, first_tok = self.prefill_one_chunk(
                session_id, temperature=temperature, top_p=top_p,
            )
        return first_tok

    # ------------------------------------------------------------------
    # Batched Plain & Fused DSpark Speculative Decode
    # ------------------------------------------------------------------
    def _shared_prefix_pages_for_batch(self, sessions: Sequence[MiniLiveSession]) -> int:
        if len(sessions) < 2:
            return 0
        min_full = min(self.tp4.slot_position(s.slot_id) // PAGE_SIZE for s in sessions)
        if min_full <= 0:
            return 0
        ref = sessions[0].page_table
        shared = 0
        for pi in range(min_full):
            p0 = ref[pi]
            if all(pi < len(s.page_table) and s.page_table[pi] == p0 for s in sessions[1:]):
                shared += 1
            else:
                break
        return shared

    def _dspark_bucket_ready(self, batch: int, mode: str) -> bool:
        depth = self.draft_k_for_batch(batch)
        # Temperature-zero rows also work in a stochastic-only warm program.
        return self.tp4.is_dspark_warm(batch, depth, mode) or (
            mode == "greedy" and self.tp4.is_dspark_warm(batch, depth, "stochastic")
        )

    def _resolve_decode_bucket(self, b_real: int, *, dspark: bool, stochastic_mode: str) -> int:
        cands = [b for b in self.BATCH_BUCKETS if b_real <= b <= self.max_slots]
        for b in cands:
            if dspark:
                if self._dspark_bucket_ready(b, stochastic_mode):
                    return b
            elif self.tp4.is_plain_sampled_warm(b):
                return b
        return cands[0] if cands else b_real

    @staticmethod
    def _remember_dispatch(store: OrderedDict[PipelineBatchSignature, Any], sig: PipelineBatchSignature, val: Any) -> None:
        store[sig] = val
        store.move_to_end(sig)
        while len(store) > 64:
            store.popitem(last=False)

    def _ensure_batch_mandatory_pages(self, sessions: Sequence[MiniLiveSession], step_q: int) -> None:
        """Pass 1 mandatory page allocation across the batch, evicting prefix entries before reporting starvation."""
        need_pages = sum(
            max(0, ((self.tp4.slot_position(s.slot_id) + step_q + PAGE_SIZE - 1) // PAGE_SIZE) - len(s.page_table))
            for s in sessions
        )
        if need_pages > 0:
            self._evict_prefix_entries_for_pages(need_pages)
        starved: list[str] = []
        for s in sessions:
            target = self.tp4.slot_position(s.slot_id) + step_q
            try:
                self.tp4.ensure_slot_pages(s.slot_id, target)
            except KVPagePoolExhausted:
                # Retry once after evicting a prefix entry (e.g. COW on a shared tail page).
                if self._evict_prefix_entries_for_pages(1) > 0:
                    try:
                        self.tp4.ensure_slot_pages(s.slot_id, target)
                        continue
                    except KVPagePoolExhausted:
                        pass
                starved.append(s.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)

    def submit_plain_step(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
        force_true_plain: bool = False,
    ) -> tuple[PipelineBatchSignature, Any, Any]:
        """Pack metadata and dispatch a Q=1 Plain decode step asynchronously (returns device futures)."""
        n_act = len(session_ids)
        if n_act == 0:
            raise ValueError("submit_plain_step requires non-empty session_ids")
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [float(top_p)] * n_act
        sig_smode = decode_sampling_mode(temps, tps)
        mini_smode = "greedy" if sig_smode == "greedy" else "stochastic"

        with self._exec_lock:
            sessions = [self.sessions[sid] for sid in session_ids]
            slot_ids = [s.slot_id for s in sessions]
            self._ensure_batch_mandatory_pages(sessions, 1)
            shared_p = self._shared_prefix_pages_for_batch(sessions)

            b_plain = self._resolve_decode_bucket(n_act, dspark=False, stochastic_mode=mini_smode)
            # Fold into already-warm fused DSpark (`anchor_only=True`) when plain isn't compiled yet,
            # unless benchmark mode requests true standalone Q=1 plain decode (`force_true_plain=True`).
            b_ds = None
            if not force_true_plain and self.tp4.has_dspark and not self.tp4.is_plain_sampled_warm(b_plain):
                b_ds = self._resolve_decode_bucket(n_act, dspark=True, stochastic_mode=mini_smode)
            if b_ds is not None and self._dspark_bucket_ready(b_ds, mini_smode):
                k_ds = self.draft_k_for_batch(b_ds)
                emitted_dev, _, next_meta_dev, eff_mode = self.tp4.submit_dspark_step(
                    slot_ids,
                    input_tokens,
                    draft_depth=k_ds,
                    temperatures=temps,
                    top_ps=tps,
                    ignore_eos=ignore_eos,
                    shared_prefix_pages=shared_p,
                    anchor_only=True,
                    batch_bucket=b_ds,
                    preallocate_lookahead=preallocate_lookahead,
                )
                tok_dev = emitted_dev[:, 0]
                b_pad = b_ds
                dispatch_info = ("dspark", b_ds, k_ds, eff_mode)
            else:
                tok_dev, next_meta_dev = self.tp4.submit_plain_sampled(
                    slot_ids,
                    input_tokens,
                    temperatures=temps,
                    top_ps=tps,
                    ignore_eos=ignore_eos,
                    shared_prefix_pages=shared_p,
                    batch_bucket=b_plain,
                    preallocate_lookahead=preallocate_lookahead,
                )
                b_pad = b_plain
                dispatch_info = ("plain", b_plain, 0, "")

            for s in sessions:
                s.page_table = self.tp4.slot_pages(s.slot_id)

            sig = make_batch_signature(
                mode="plain",
                session_ids=session_ids,
                temperatures=temps,
                top_ps=tps,
                shared_p=shared_p,
                b_pad=b_pad,
                pb=int(self.tp4.max_pages_per_seq),
                verify_q=1,
                stochastic_mode=sig_smode,
                use_adaptive=False,
            )
            self._remember_dispatch(self._plain_sig_dispatch, sig, dispatch_info)
            return sig, tok_dev, next_meta_dev

    def submit_plain_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: Any,
    ) -> tuple[Any, Any]:
        """Dispatch a chained Plain decode step directly from on-device `next_meta` (zero H2D)."""
        with self._exec_lock:
            dispatch = self._plain_sig_dispatch.get(sig)
            if dispatch is not None and dispatch[0] == "dspark":
                _, b_ds, k_ds, eff_mode = dispatch
                emitted_dev, _, next_meta_dev = self.tp4.submit_dspark_step_from_meta(
                    b_ds, k_ds, eff_mode, meta_dev
                )
                return emitted_dev[:, 0], next_meta_dev
            b_plain = dispatch[1] if dispatch is not None else int(sig.b_pad)
            return self.tp4.submit_plain_sampled_from_meta(b_plain, meta_dev)

    def commit_plain_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        input_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
    ) -> None:
        """Commit host `token_ids`, slot positions, and counters for a materialized Plain decode step."""
        with self._exec_lock:
            for i, sid in enumerate(session_ids):
                if not emitted_tokens[i]:
                    continue
                s = self.sessions.get(sid)
                if s is not None:
                    self.tp4.advance_slot_position(s.slot_id, 1)
                    s.token_ids.append(int(input_tokens[i]))
                    s.page_table = self.tp4.slot_pages(s.slot_id)
                    s.dspark_pos = self.tp4.slot_position(s.slot_id)
                self.total_decode_tokens += 1

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
        force_true_plain: bool = False,
    ) -> list[int]:
        """Single-step batched Q=1 decode across `B` sessions."""
        n_act = len(session_ids)
        if n_act == 0:
            return []
        _, tok_dev, _ = self.submit_plain_step(
            session_ids,
            input_tokens,
            temperatures=temperatures,
            top_ps=top_ps,
            top_p=top_p,
            preallocate_lookahead=False,
            ignore_eos=ignore_eos,
            force_true_plain=force_true_plain,
        )
        next_np = np.asarray(tok_dev, dtype=np.int32)
        out_tokens = [int(next_np[i]) for i in range(n_act)]
        self.commit_plain_materialized(
            session_ids,
            input_tokens,
            [(tok,) for tok in out_tokens],
        )
        return out_tokens

    def submit_dspark_step(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
    ) -> tuple[PipelineBatchSignature, Any, Any, Any]:
        """Pack metadata and dispatch a fused DSpark step asynchronously (returns device futures)."""
        n_act = len(session_ids)
        if n_act == 0:
            raise ValueError("submit_dspark_step requires non-empty session_ids")
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [float(top_p)] * n_act
        sig_smode = decode_sampling_mode(temps, tps)
        mini_smode = "greedy" if sig_smode == "greedy" else "stochastic"

        with self._exec_lock:
            sessions = [self.sessions[sid] for sid in session_ids]
            slot_ids = [s.slot_id for s in sessions]
            b_pad = self._resolve_decode_bucket(n_act, dspark=True, stochastic_mode=mini_smode)
            k_draft = self.draft_k_for_batch(b_pad)
            verify_q = k_draft + 1

            self._ensure_batch_mandatory_pages(sessions, verify_q)
            shared_p = self._shared_prefix_pages_for_batch(sessions)

            t0 = time.perf_counter()
            emitted_dev, counts_dev, next_meta_dev, eff_mode = self.tp4.submit_dspark_step(
                slot_ids,
                anchor_tokens,
                draft_depth=k_draft,
                temperatures=temps,
                top_ps=tps,
                ignore_eos=ignore_eos,
                shared_prefix_pages=shared_p,
                anchor_only=False,
                batch_bucket=b_pad,
                preallocate_lookahead=preallocate_lookahead,
            )
            self._dspark_dispatch_ts.setdefault(b_pad, deque()).append(t0)
            for s in sessions:
                s.page_table = self.tp4.slot_pages(s.slot_id)

            sig = make_batch_signature(
                mode="dspark",
                session_ids=session_ids,
                temperatures=temps,
                top_ps=tps,
                shared_p=shared_p,
                b_pad=b_pad,
                pb=int(self.tp4.max_pages_per_seq),
                verify_q=verify_q,
                stochastic_mode=sig_smode,
                use_adaptive=False,
            )
            self._remember_dispatch(self._dspark_sig_dispatch, sig, (b_pad, k_draft, eff_mode))
            return sig, emitted_dev, counts_dev, next_meta_dev

    def submit_dspark_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: Any,
    ) -> tuple[Any, Any, Any]:
        """Dispatch a chained fused DSpark step directly from on-device `next_meta` (zero H2D)."""
        with self._exec_lock:
            dispatch = self._dspark_sig_dispatch.get(sig)
            if dispatch is not None:
                b_pad, k_draft, eff_mode = dispatch
            else:
                b_pad = int(sig.b_pad)
                k_draft = max(1, int(sig.verify_q) - 1)
                mini_smode = "greedy" if sig.stochastic_mode == "greedy" else "stochastic"
                eff_mode = (
                    "stochastic"
                    if (
                        mini_smode == "greedy"
                        and not self.tp4.is_dspark_warm(b_pad, k_draft, "greedy")
                        and self.tp4.is_dspark_warm(b_pad, k_draft, "stochastic")
                    )
                    else mini_smode
                )
            t0 = time.perf_counter()
            emitted_dev, counts_dev, next_meta_dev = self.tp4.submit_dspark_step_from_meta(
                b_pad, k_draft, eff_mode, meta_dev
            )
            self._dspark_dispatch_ts.setdefault(b_pad, deque()).append(t0)
            return emitted_dev, counts_dev, next_meta_dev

    def commit_dspark_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        anchor_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
        *,
        b_pad: int | None = None,
    ) -> None:
        """Commit host `token_ids`, slot positions, and bucket telemetry for a materialized DSpark step."""
        with self._exec_lock:
            b_pad_stat = (
                int(b_pad)
                if b_pad is not None
                else self._resolve_decode_bucket(max(1, len(session_ids)), dspark=True, stochastic_mode="stochastic")
            )
            k_draft = max(1, self.draft_k_for_batch(b_pad_stat) or int(self.draft_depth or 1))
            ts_q = self._dspark_dispatch_ts.get(b_pad_stat)
            t0 = ts_q.popleft() if ts_q else None
            step_ms = max(0.0, (time.perf_counter() - t0) * 1000.0) if t0 is not None else 0.0

            live_rows = 0
            step_emitted = 0
            step_draft_accepted = 0
            for i, sid in enumerate(session_ids):
                em = emitted_tokens[i]
                if not em:
                    continue
                na = len(em)
                sess = self.sessions.get(sid)
                if sess is not None:
                    self.tp4.advance_slot_position(sess.slot_id, na)
                    # Committed input tokens are [anc, em[0], ..., em[na-2]] (len == na); em[na-1] is next anchor.
                    sess.token_ids.append(int(anchor_tokens[i]))
                    if na > 1:
                        sess.token_ids.extend(int(t) for t in em[: na - 1])
                    sess.page_table = self.tp4.slot_pages(sess.slot_id)
                    sess.dspark_pos = self.tp4.slot_position(sess.slot_id)
                self.dspark_steps += 1
                self.dspark_accepted_total += na
                self.total_decode_tokens += na
                live_rows += 1
                step_emitted += na
                step_draft_accepted += max(0, na - 1)

            if live_rows > 0:
                rec = self._dspark_bucket_telemetry.setdefault(
                    b_pad_stat,
                    {
                        "draft_k": k_draft,
                        "steps": 0,
                        "rows": 0,
                        "accepted_tokens": 0,
                        "emitted_tokens": 0,
                        "total_step_ms": 0.0,
                    },
                )
                rec["draft_k"] = k_draft
                rec["steps"] = int(rec["steps"]) + 1
                rec["rows"] = int(rec["rows"]) + live_rows
                occ_key = f"occupied_{live_rows}"
                rec[occ_key] = int(rec.get(occ_key, 0)) + 1
                rec["accepted_tokens"] = int(rec["accepted_tokens"]) + step_draft_accepted
                rec["emitted_tokens"] = int(rec["emitted_tokens"]) + step_emitted
                rec["total_step_ms"] = float(rec["total_step_ms"]) + step_ms

    def decode_step_dspark(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
    ) -> list[list[int]]:
        """Fused single-call DSpark Speculative Decode (`draft K(B) -> verify K(B)+1 -> stop-clamp -> scatter`)."""
        n_total = len(session_ids)
        if n_total == 0:
            return []
        temps = list(temperatures) if temperatures is not None else [0.0] * n_total
        tps = list(top_ps) if top_ps is not None else [float(top_p)] * n_total

        if not self.tp4.has_dspark or self.draft_depth <= 0:
            return [
                [t]
                for t in self.decode_step_plain(
                    session_ids,
                    anchor_tokens,
                    temperatures=temps,
                    top_ps=tps,
                    top_p=top_p,
                    ignore_eos=ignore_eos,
                )
            ]

        with self._exec_lock:
            # Fixed-point filter so sessions near max_context fall back cleanly to plain Q=1.
            cand_indices = list(range(n_total))
            plain_indices: list[int] = []
            while cand_indices:
                smode_c = "stochastic" if any(temps[i] > 1e-5 for i in cand_indices) else "greedy"
                b_c = self._resolve_decode_bucket(len(cand_indices), dspark=True, stochastic_mode=smode_c)
                vq_c = self.verify_q_for_batch(b_c)
                next_cands: list[int] = []
                for idx in cand_indices:
                    sess = self.sessions[session_ids[idx]]
                    if len(sess.token_ids) + vq_c <= self.max_context:
                        next_cands.append(idx)
                    else:
                        plain_indices.append(idx)
                if len(next_cands) == len(cand_indices):
                    break
                cand_indices = next_cands

            results: list[list[int]] = [[] for _ in range(n_total)]
            if plain_indices:
                p_out = self.decode_step_plain(
                    [session_ids[i] for i in plain_indices],
                    [anchor_tokens[i] for i in plain_indices],
                    temperatures=[temps[i] for i in plain_indices],
                    top_ps=[tps[i] for i in plain_indices],
                    top_p=top_p,
                    ignore_eos=([ignore_eos[i] for i in plain_indices] if ignore_eos is not None else None),
                )
                for idx, tok in zip(plain_indices, p_out):
                    results[idx] = [tok]

            if not cand_indices:
                return results

            spec_sids = [session_ids[i] for i in cand_indices]
            spec_anchors = [int(anchor_tokens[i]) for i in cand_indices]
            spec_temps = [temps[i] for i in cand_indices]
            spec_tps = [tps[i] for i in cand_indices]
            spec_ign = [bool(ignore_eos[i]) for i in cand_indices] if ignore_eos is not None else None

            sig, emitted_dev, counts_dev, _ = self.submit_dspark_step(
                spec_sids,
                spec_anchors,
                temperatures=spec_temps,
                top_ps=spec_tps,
                top_p=top_p,
                preallocate_lookahead=False,
                ignore_eos=spec_ign,
            )
            emitted_np = np.asarray(emitted_dev, dtype=np.int32)
            counts_np = np.asarray(counts_dev, dtype=np.int32)
            vq = int(sig.verify_q)
            emitted_tuples: list[tuple[int, ...]] = []
            for i, orig_idx in enumerate(cand_indices):
                na = max(1, min(vq, int(counts_np[i])))
                row = [int(x) for x in emitted_np[i, :na]]
                emitted_tuples.append(tuple(row))
                results[orig_idx] = row
            self.commit_dspark_materialized(spec_sids, spec_anchors, emitted_tuples, b_pad=sig.b_pad)
            return results

    # ------------------------------------------------------------------
    # Staged Warmup, Compile-Cache Quiescence & Numerical Canary Probe
    # ------------------------------------------------------------------
    def compile_cache_static_params(self) -> dict[str, Any]:
        """Static buffer dimensions affecting Mini XLA persistent compilation cache keys."""
        return {
            "model_family": "inkling2_mini",
            "global_kv_pages": int(self.global_kv_pages),
            "max_slots": int(self.max_slots),
            "max_context": int(self.max_context),
            "kv_mode": str(self.kv_mode),
            "draft_depth": int(self.draft_depth),
            "batch_draft_depths": dict(self.batch_draft_depths) if self.batch_draft_depths else None,
            "has_dspark": bool(self.tp4.has_dspark and self.draft_depth > 0),
            "page_size": int(PAGE_SIZE),
        }

    def _get_compile_cond(self) -> threading.Condition:
        cond = getattr(self, "_compile_cond", None)
        if cond is None:
            lock = getattr(self, "_compile_lock", None)
            if lock is None:
                lock = threading.RLock()
                self._compile_lock = lock
            cond = threading.Condition(lock)
            self._compile_cond = cond
            if not hasattr(self, "_warmup_waves"):
                self._warmup_waves = 0
            if not hasattr(self, "_compiles_in_flight"):
                self._compiles_in_flight = 0
            if not hasattr(self, "_compile_quiesce_waiters"):
                self._compile_quiesce_waiters = 0
        return cond

    @contextmanager
    def _warmup_compile_wave(self) -> Iterator[None]:
        """Admit one whole parallel compile wave before a pending cache snapshot."""
        cond = self._get_compile_cond()
        with cond:
            cond.wait_for(lambda: not getattr(self, "_compile_quiesce_waiters", 0))
            self._warmup_waves = int(getattr(self, "_warmup_waves", 0)) + 1
        try:
            yield
        finally:
            with cond:
                self._warmup_waves = max(0, int(getattr(self, "_warmup_waves", 1)) - 1)
                cond.notify_all()

    @contextmanager
    def _track_compile_call(self, *, in_wave: bool = True) -> Iterator[None]:
        """Track an active XLA compile without holding `_compile_lock` across compilation."""
        cond = self._get_compile_cond()
        with cond:
            if not in_wave:
                cond.wait_for(lambda: not getattr(self, "_compile_quiesce_waiters", 0))
            self._compiles_in_flight = int(getattr(self, "_compiles_in_flight", 0)) + 1
        try:
            yield
        finally:
            with cond:
                self._compiles_in_flight = max(0, int(getattr(self, "_compiles_in_flight", 1)) - 1)
                cond.notify_all()

    @contextmanager
    def quiesce_compiles_for_cache_snapshot(self, timeout_s: float | None = None) -> Iterator[bool]:
        """Pause new compile waves and wait until 0 compiles are in flight before snapshotting cache."""
        cond = self._get_compile_cond()
        with cond:
            self._compile_quiesce_waiters = int(getattr(self, "_compile_quiesce_waiters", 0)) + 1
            try:
                if timeout_s is None:
                    cond.wait_for(lambda: not getattr(self, "_warmup_waves", 0))
                    eff_timeout = 0.5
                else:
                    eff_timeout = max(0.0, float(timeout_s))
                acquired = cond.wait_for(
                    lambda: not getattr(self, "_warmup_waves", 0) and not getattr(self, "_compiles_in_flight", 0),
                    timeout=eff_timeout,
                )
            except BaseException:
                self._compile_quiesce_waiters = max(0, int(getattr(self, "_compile_quiesce_waiters", 1)) - 1)
                cond.notify_all()
                raise
        try:
            yield bool(acquired)
        finally:
            with cond:
                self._compile_quiesce_waiters = max(0, int(getattr(self, "_compile_quiesce_waiters", 1)) - 1)
                cond.notify_all()

    @staticmethod
    def _resolve_warmup_dspark_modes() -> tuple[str, ...]:
        """Lean default: compile only `stochastic` (which also serves greedy rows with 0 live compiles)."""
        if os.environ.get("TORAD_MINI_WARMUP_BOTH_MODES", "").strip().lower() in ("1", "true", "yes", "on"):
            return ("greedy", "stochastic")
        if os.environ.get("TORAD_MINI_WARMUP_GREEDY_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
            return ("greedy",)
        return ("stochastic",)

    def warmup_shapes(
        self,
        *,
        tier: str = "all",
        max_compile_workers: int | None = None,
        run_dummy_exec: bool = True,
        on_wave_done: Callable[[], None] | None = None,
        include_vision: bool = False,
        warmup_spec: Any = None,
    ) -> dict[str, Any]:
        """Staged parallel XLA warmup compatible with `BackgroundShapeWarmer` and compile-cache publishing."""
        del include_vision
        if max_compile_workers is None:
            is_tpu = bool(self.devices and getattr(self.devices[0], "platform", "") == "tpu")
            default_workers = min(8, max(2, (os.cpu_count() or 4) // 8)) if is_tpu else 1
            max_compile_workers = int(os.environ.get("TORAD_TPU_WARMUP_WORKERS", default_workers))
        workers = int(max_compile_workers)
        if workers < 1:
            raise ValueError("warmup compile workers must be at least 1")

        timings: dict[str, float] = {}
        timings_lock = threading.Lock()
        active_buckets = [b for b in self.BATCH_BUCKETS if b <= self.max_slots]
        if not active_buckets:
            active_buckets = [1]

        def _run_compile_wave(tasks: Sequence[tuple[str, Callable[[], Any]]]) -> None:
            if not tasks:
                return

            def _exec_one(label: str, fn: Callable[[], Any]) -> None:
                t0 = time.perf_counter()
                with self._track_compile_call(in_wave=True):
                    fn()
                dt = time.perf_counter() - t0
                with timings_lock:
                    timings[label] = dt

            with self._warmup_compile_wave():
                if workers == 1 or len(tasks) == 1:
                    for label, fn in tasks:
                        _exec_one(label, fn)
                else:
                    n_pool = min(workers, len(tasks))
                    with ThreadPoolExecutor(max_workers=n_pool, thread_name_prefix="mini-warmup") as pool:
                        futs = [pool.submit(_exec_one, label, fn) for label, fn in tasks]
                        for fut in futs:
                            fut.result()
            if callable(on_wave_done):
                on_wave_done()

        def _run_chunked_waves(tasks: Sequence[tuple[str, Callable[[], Any]]]) -> None:
            if not tasks:
                return
            step = max(1, workers)
            for idx in range(0, len(tasks), step):
                _run_compile_wave(tasks[idx : idx + step])

        def _run_dummy_helpers(prefill_w: int) -> None:
            with self._exec_lock:
                sid = self.tp4.allocate_slot()
                try:
                    # Zero-side-effect execution check on essential prefill + snapshot extract/restore/COW.
                    self.tp4.prefill_chunk(sid, [0], return_logits=True, bucket_width=prefill_w)
                    snap = self.tp4.extract_slot_snapshot(sid)
                    self.tp4.restore_slot_snapshot(sid, snap, self.tp4.slot_pages(sid))
                    self.tp4._copy_page(0, 0)
                finally:
                    self.tp4.free_slot(sid)

        eff_smodes = self._resolve_warmup_dspark_modes()

        if warmup_spec is not None:
            plan = warmup_spec.to_warmup_tier() if hasattr(warmup_spec, "to_warmup_tier") else warmup_spec
            req_prefill = {int(s.q_len) for s in getattr(plan, "prefill", ())}
            prefill_ws = [
                w for w in (MINI_PRIMARY_PREFILL_CHUNK, PAGE_SIZE, 512, 256)
                if not req_prefill or w in req_prefill or (w == 256 and any(q < 256 for q in req_prefill))
            ]
            if not prefill_ws:
                prefill_ws = [MINI_PRIMARY_PREFILL_CHUNK, PAGE_SIZE, 512, 256]

            pf_tasks: list[tuple[str, Callable[[], Any]]] = [
                (f"prefill_{w}_s", (lambda _w=w: self.tp4.compile_prefill(_w, return_logits=True)))
                for w in prefill_ws
            ]
            _run_chunked_waves(pf_tasks)

            has_ds = self.tp4.has_dspark and self.draft_depth > 0
            seen_decode: set[tuple[str, int, str]] = set()
            dec_tasks: list[tuple[str, Callable[[], Any]]] = []
            for ds in getattr(plan, "decode", ()):
                b = int(ds.batch_size)
                if b not in active_buckets:
                    continue
                is_plain = bool(getattr(ds, "plain", False)) or not has_ds
                if is_plain:
                    key = ("plain", b, "all")
                    if key in seen_decode:
                        continue
                    seen_decode.add(key)
                    dec_tasks.append((f"plain_b{b}_s", (lambda _b=b: self.tp4.compile_plain_sampled(_b))))
                else:
                    k = self.draft_k_for_batch(b)
                    ds_mode = str(getattr(ds, "stochastic_mode", "full_vocab"))
                    smodes = ("stochastic",) if ds_mode == "top_p" else eff_smodes
                    for smode in smodes:
                        key = ("dspark", b, smode)
                        if key in seen_decode:
                            continue
                        seen_decode.add(key)
                        dec_tasks.append(
                            (
                                f"dspark_b{b}_k{k}_{smode}_s",
                                (lambda _b=b, _k=k, _m=smode: self.tp4.compile_dspark(_b, _k, _m)),
                            )
                        )
            _run_chunked_waves(dec_tasks)

            if run_dummy_exec and getattr(plan, "slot_page_helpers", True):
                _run_dummy_helpers(prefill_ws[0])
                if callable(on_wave_done):
                    on_wave_done()
            self.maybe_refresh_cached_hbm(min_interval_s=0.0)
            return timings

        essential_bs = [1]
        if active_buckets[-1] != 1:
            essential_bs.append(active_buckets[-1])
        secondary_bs = [b for b in active_buckets if b not in essential_bs]

        def _decode_tasks_for_bucket(b: int) -> list[tuple[str, Callable[[], Any]]]:
            tasks: list[tuple[str, Callable[[], Any]]] = []
            if self.tp4.has_dspark and self.draft_depth > 0:
                k = self.draft_k_for_batch(b)
                for smode in eff_smodes:
                    tasks.append(
                        (
                            f"dspark_b{b}_k{k}_{smode}_s",
                            (lambda _b=b, _k=k, _m=smode: self.tp4.compile_dspark(_b, _k, _m)),
                        )
                    )
                if tier == "all":
                    # Warm standalone Q=1 m=1 plain decode when full eager warmup (`tier="all"`) is requested,
                    # while staged production serving (`tier="essential"/"secondary"`) stays lean via `anchor_only`.
                    tasks.append((f"plain_b{b}_s", (lambda _b=b: self.tp4.compile_plain_sampled(_b))))
            else:
                tasks.append((f"plain_b{b}_s", (lambda _b=b: self.tp4.compile_plain_sampled(_b))))
            return tasks

        if tier in ("essential", "all"):
            essential_tasks: list[tuple[str, Callable[[], Any]]] = [
                (
                    f"prefill_{MINI_PRIMARY_PREFILL_CHUNK}_s",
                    lambda: self.tp4.compile_prefill(MINI_PRIMARY_PREFILL_CHUNK, return_logits=True),
                ),
                (
                    f"prefill_{PAGE_SIZE}_s",
                    lambda: self.tp4.compile_prefill(PAGE_SIZE, return_logits=True),
                ),
            ]
            for b in essential_bs:
                essential_tasks.extend(_decode_tasks_for_bucket(b))
            _run_chunked_waves(essential_tasks)
            if run_dummy_exec:
                _run_dummy_helpers(MINI_PRIMARY_PREFILL_CHUNK)
                if callable(on_wave_done):
                    on_wave_done()

        if tier in ("secondary", "all"):
            secondary_tasks: list[tuple[str, Callable[[], Any]]] = [
                ("prefill_512_s", lambda: self.tp4.compile_prefill(512, return_logits=True)),
                ("prefill_256_s", lambda: self.tp4.compile_prefill(256, return_logits=True)),
            ]
            for b in secondary_bs:
                secondary_tasks.extend(_decode_tasks_for_bucket(b))
            _run_chunked_waves(secondary_tasks)

        self.maybe_refresh_cached_hbm(min_interval_s=0.0)
        return timings

    def run_numerical_canary_probe(
        self,
        prompt_tokens: Sequence[int],
        top_k: int = 8,
        *,
        skip_if_busy: bool = False,
    ) -> tuple[tuple[int, ...], tuple[float, ...], bool, float] | None:
        """Run a fresh target prefill without publishing prefix cache entries (for `NumericalCanaryV3`)."""
        with self._exec_lock:
            if skip_if_busy and (self.sessions or self.tp4.free_slot_count() <= 0):
                return None
            tokens = [int(t) for t in prompt_tokens]
            if not 0 < len(tokens) <= self.max_context:
                raise ValueError(f"Canary prompt length must be in [1, {self.max_context}], got {len(tokens)}")
            sid = self.tp4.allocate_slot()
            try:
                logits_dev = self.tp4.prefill(sid, tokens, return_logits=True, max_chunk=PAGE_SIZE)
                logits_np = np.asarray(logits_dev, dtype=np.float32)
            finally:
                self.tp4.free_slot(sid)

            logit_l2 = float(np.linalg.norm(logits_np))
            k = max(1, min(int(top_k), int(logits_np.shape[0])))
            top_idx = np.argpartition(-logits_np, k - 1)[:k]
            top_idx = top_idx[np.argsort(-logits_np[top_idx])]
            max_l = float(np.max(logits_np))
            lse = max_l + float(np.log(np.sum(np.exp(logits_np - max_l))))
            logprobs = logits_np[top_idx] - lse
            has_nonfinite = (not math.isfinite(logit_l2)) or (not bool(np.all(np.isfinite(logprobs))))
            return tuple(int(i) for i in top_idx), tuple(float(v) for v in logprobs), has_nonfinite, logit_l2


# ---------------------------------------------------------------------------
# Mini Startup Loader for `torad_tpu.startup`
# ---------------------------------------------------------------------------
def load_mini_serving_components(
    config: Any,  # ServerConfig
    cache_dir: Path,
    *,
    compile_cache_path: Path | None = None,
    cache_tag: str | None = None,
    restored_cache_keys: set[str] | None = None,
) -> tuple[Any, Any, Any]:
    """Load 4-chip `MiniTP4Weights`, optional `MiniDSparkWeights`, and `Tokenizer`."""
    import jax
    from jax.sharding import Mesh
    from tokenizers import Tokenizer

    from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint
    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import download_file_parallel
    from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import _read_src_bytes
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import maybe_restore_compile_cache_from_checkpoint

    if compile_cache_path is not None:
        raw_mirrors = os.environ.get("TORAD_TPU_COMPILE_CACHE_MIRRORS", "")
        for entry in raw_mirrors.split(","):
            prefix = entry.strip().rstrip("/")
            if prefix:
                maybe_restore_compile_cache_from_checkpoint(
                    prefix,
                    compile_cache_path,
                    cache_tag=cache_tag,
                    restored_cache_keys=restored_cache_keys,
                )
                break

    devices = list(jax.devices())
    if len(devices) != V5P_NUM_CHIPS:
        raise RuntimeError(
            f"Inkling 2 Mini TP=4 serving requires {V5P_NUM_CHIPS} TPU devices, found {len(devices)}"
        )
    mesh = Mesh(np.array(devices), ("tp",))

    ckpt = MiniCheckpoint(config.model)
    weights = ckpt.load_tp4(mesh)
    manifest_raw = _read_src_bytes(
        ckpt.index.base_source,
        ckpt.index.is_url,
        "model.safetensors.index.json",
    )
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()

    # Resolve tokenizer from explicit --tokenizer, checkpoint dir/repo, or downloaded cache.
    if config.tokenizer:
        tok_src = str(config.tokenizer)
        if tok_src.startswith(("http://", "https://", "gs://")):
            tok_path = download_file_parallel(tok_src, cache_dir / "mini_tokenizer.json", max_workers=8)
        else:
            tok_path = Path(tok_src).expanduser()
    elif ckpt.index.is_url:
        tok_url = f"{ckpt.index.base_source.rstrip('/')}/tokenizer.json"
        tok_path = download_file_parallel(tok_url, cache_dir / "mini_tokenizer.json", max_workers=8)
    else:
        tok_path = Path(ckpt.index.base_source) / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in Mini checkpoint directory {ckpt.index.base_source}")
    tokenizer_sha256 = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(tok_path))

    dspark_w = None
    if int(config.draft_depth) > 0:
        mtp_src = config.dspark if config.dspark else "auto"
        try:
            dspark_w = ckpt.load_dspark_tp4(
                mesh,
                mtp_source=mtp_src,
                unembed=weights.unembed,
                cache_path=cache_dir / "mini_dspark_mtp.safetensors",
            )
        except FileNotFoundError:
            if config.dspark:
                raise
            # Graceful fallback when serving a local checkpoint snapshot without mtp.safetensors.
            dspark_w = None

    return (mesh, weights, manifest_sha256, tokenizer_sha256), dspark_w, tokenizer


def build_mini_serving_engine(
    config: Any,  # ServerConfig
    mesh_and_weights: tuple[Any, ...],
    dspark_w: Any,
    tokenizer: Any,
) -> MiniLiveTPUEngine:
    """Construct `MiniLiveTPUEngine` with automatic HBM KV sizing and Small-compatible defaults."""
    from torad_tpu.models.inkling2_mini.tp4_engine import MiniTP4Engine
    from torad_tpu.config.cache import clamp_host_kv_gb_to_available_ram
    from torad_tpu.scheduler.tokens import resolve_stop_token_ids

    if len(mesh_and_weights) == 4:
        mesh, weights, manifest_sha256, tokenizer_sha256 = mesh_and_weights
    else:
        mesh, weights = mesh_and_weights
        manifest_sha256, tokenizer_sha256 = "", ""
    kv_mode = str(config.kv_mode)
    if kv_mode not in MINI_KV_MODES:
        raise ValueError(
            f"Inkling 2 Mini supports --kv-mode in {MINI_KV_MODES}, got {kv_mode!r}"
        )

    global_kv_pages = int(config.global_kv_pages)
    if global_kv_pages <= 0:
        gc.collect()
        global_kv_pages = recommend_mini_global_kv_pages(
            list(mesh.devices.flat),
            max_slots=int(config.max_batch_size),
            has_dspark=(dspark_w is not None),
            kv_mode=kv_mode,
        )

    max_pages_per_seq = max(1, min(global_kv_pages, (int(config.max_context) + PAGE_SIZE - 1) // PAGE_SIZE))
    stop_ids = tuple(sorted(resolve_stop_token_ids(tokenizer)))
    eff_draft = min(7, int(config.draft_depth)) if dspark_w is not None else 0

    tp4 = MiniTP4Engine(
        mesh,
        weights,
        dspark_weights=dspark_w,
        draft_depth=eff_draft,
        stop_token_ids=stop_ids,
        max_slots=int(config.max_batch_size),
        num_phys_pages=global_kv_pages,
        max_pages_per_seq=max_pages_per_seq,
        kv_mode=kv_mode,
    )
    host_kv_gb = clamp_host_kv_gb_to_available_ram(float(config.host_kv_gb))
    eng = MiniLiveTPUEngine(
        tp4,
        max_context=int(config.max_context),
        draft_depth=eff_draft,
        batch_draft_depths=config.batch_draft_depths,
        stop_token_ids=stop_ids,
        host_kv_budget_bytes=max(1, int(host_kv_gb * (1024**3))),
    )
    eng.manifest_sha256 = str(manifest_sha256)
    eng.tokenizer_sha256 = str(tokenizer_sha256)
    return eng


__all__ = [
    "MINI_DEFAULT_MODEL_ID",
    "MINI_KV_MODES",
    "MiniLiveSession",
    "MiniLiveTPUEngine",
    "MiniPrefixCacheView",
    "build_mini_serving_engine",
    "is_mini_model_source",
    "load_mini_serving_components",
    "recommend_mini_global_kv_pages",
]
