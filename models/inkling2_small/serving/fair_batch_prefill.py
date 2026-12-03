# cython: annotation_typing=False
"""Per-tenant fair scheduling, ragged packed prefill, and adaptive speculative decoding (TPU v3).

Three scheduler-side pieces for the multi-tenant `v3` serving stack, designed to plug
into `v3_async_scheduler.py` without editing it (this module owns no globals):

1. `VirtualTokenCounterSchedulerV3` — Multi-Tenant Fair Queueing with a virtual token
   counter, after "VTC" (OSDI '24). Each tenant carries a virtual service counter `V`.
   Work is charged to the counter in weighted tokens
   (`w_hbm_cached * hbm_cached + w_host_h2d * host_h2d + w_cold_prefill * cold_prefill`
   `+ w_decode * decode`) reflecting real v5p-8 cost. When a tenant transitions from
   empty/idle to backlogged, its counter is lifted to `max(V[t], min_active_V)` so an
   idle tenant cannot hoard unbounded priority credit over tenants actively being served
   (the OSDI '24 work-conserving invariant). `pop_next_fair_request` serves the backlogged
   tenant with the smallest `V` and is bounded by `max_skips` so head-of-line starvation is
   impossible; `select_preemption_victim` picks the zero-drop preemption victim by highest
   `V`, breaking ties by fewest uncommitted decode tokens, never picking a pinned session.

2. `RaggedPrefillBatchV3` / `pack_ragged_prefill_chunks_v3` — packs `1..K` concurrent
   prefill chunks into one padded `Q` bucket in `(16, 32, 64, 128, 256, 512, 1024, 2048)`,
   honoring `max_total_tokens` and a per-request `align_to_page_boundary` flag. Produces the
   exact arrays a single packed TPU forward pass needs (`tok_ids`, `q_positions`,
   `token_slot_ids`, `segment_ids`, `write_phys`, `write_offs`, `valid_tok_mask`,
   `segment_causal_mask`) plus `session_slices` so `prefill_batched_chunks` can extract each
   completed session's `last_idx` logit and emit the `list[tuple[int, int | None]]` contract
   consumed by `AsyncLiveTPUv3Scheduler._step_prefill_chunk`.

3. `BatchAwareDraftControllerV3` — picks the speculative horizon `draft_k` in `(0, 1, 3, 7)`
   (verify widths `1/2/4/8`) by maximizing expected cluster goodput
   `B * (1 + sum_i alpha^i) / step_ms(B, verify_q, max_seq_len)`, with hysteresis so the
   choice does not oscillate step-to-step, and an optional EMA of acceptance rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

from models.inkling2_small.serving.adaptive_chunked_prefill_planner import (
    DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    QuadraticPrefillCostModel,
    WARM_PREFILL_CHUNK_BUCKETS,
    compute_dynamic_prefill_chunk_budget,
)

__all__ = [
    "PreemptionCandidate",
    "FairRequest",
    "VirtualTokenCounterSchedulerV3",
    "RaggedPrefillRequest",
    "RaggedSessionSlice",
    "RaggedPrefillBatchV3",
    "pack_ragged_prefill_chunks_v3",
    "dynamic_ragged_prefill_token_budget_v3",
    "RAGGED_PREFILL_BUCKETS",
    "BatchAwareDraftControllerV3",
    "expected_accepted_tokens",
]

RAGGED_PREFILL_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048)


# ===========================================================================
# 1. Virtual Token Counter — fair per-tenant scheduling
# ===========================================================================
@dataclass
class FairRequest:
    """One queued unit of tenant work to be fairly ordered by the VTC.

    Attributes:
        request_id: caller-chosen identifier (returned by `pop_next_fair_request`).
        tenant_id: owning tenant; defaults to `"default"`.
        session_id: optional serving session id (for pinning / bookkeeping).
        prompt_tokens: tokens still to prefill (for the caller's cost accounting).
        seq: internal monotonic sequence number (tie-breaks equal virtual times).
        skips: times this request was passed over by `pop_next_fair_request`.
    """

    request_id: str
    tenant_id: str = "default"
    session_id: Optional[str] = None
    prompt_tokens: int = 0
    seq: int = 0
    skips: int = 0


@dataclass(frozen=True)
class PreemptionCandidate:
    """Snapshot of an active session considered for zero-drop preemption."""

    session_id: str
    tenant_id: str = "default"
    uncommitted_tokens: int = 0
    pinned: bool = False


def _as_candidate(obj: Union[PreemptionCandidate, Mapping[str, Any], Any]) -> PreemptionCandidate:
    if isinstance(obj, PreemptionCandidate):
        return obj
    if isinstance(obj, Mapping):
        get = obj.get
        return PreemptionCandidate(
            session_id=str(get("session_id")),
            tenant_id=str(get("tenant_id", "default")),
            uncommitted_tokens=int(get("uncommitted_tokens", get("uncommitted_decode_tokens", 0))),
            pinned=bool(get("pinned", False)),
        )
    return PreemptionCandidate(
        session_id=str(getattr(obj, "session_id")),
        tenant_id=str(getattr(obj, "tenant_id", "default")),
        uncommitted_tokens=int(
            getattr(obj, "uncommitted_tokens", getattr(obj, "uncommitted_decode_tokens", 0))
        ),
        pinned=bool(getattr(obj, "pinned", False)),
    )


class VirtualTokenCounterSchedulerV3:
    """Multi-tenant fair queue with a virtual token counter per tenant (OSDI '24 VTC).

    Weights (per token): `w_hbm_cached` (HBM-resident cached reads, nearly free),
    `w_host_h2d` (host->device prefetch), `w_cold_prefill` (fresh prefill compute),
    `w_decode` (decode step, HBM-bandwidth dominated, so the heaviest per-token price).
    """

    def __init__(
        self,
        *,
        w_hbm_cached: float = 0.0,
        w_host_h2d: float = 0.05,
        w_cold_prefill: float = 1.0,
        w_decode: float = 3.0,
        max_skips: int = 8,
    ) -> None:
        if max_skips < 1:
            raise ValueError(f"max_skips must be >= 1, got {max_skips}")
        self.w_hbm_cached = float(w_hbm_cached)
        self.w_host_h2d = float(w_host_h2d)
        self.w_cold_prefill = float(w_cold_prefill)
        self.w_decode = float(w_decode)
        self.max_skips = int(max_skips)
        self._v: Dict[str, float] = {}
        self._pending: list[FairRequest] = []
        self._active: Dict[str, int] = {}
        self._seq = 0

    # -- counter introspection -----------------------------------------------
    def virtual_time(self, tenant_id: str) -> float:
        return self._v.get(tenant_id, 0.0)

    def pending_count(self, tenant_id: Optional[str] = None) -> int:
        if tenant_id is None:
            return len(self._pending)
        return sum(1 for r in self._pending if r.tenant_id == tenant_id)

    def active_count(self, tenant_id: str) -> int:
        return self._active.get(tenant_id, 0)

    def inflight_count(self, tenant_id: str) -> int:
        return self.pending_count(tenant_id) + self.active_count(tenant_id)

    def _min_active_v(self, exclude: Optional[str] = None) -> float:
        candidates = [
            self._v.get(t, 0.0) for t, n in self._active.items() if n > 0 and t != exclude
        ]
        return min(candidates) if candidates else 0.0

    def lift_on_arrival(self, tenant_id: str, busy_tenants: Iterable[str]) -> float:
        """Raise an arriving idle tenant's counter so idle time is not banked as credit.

        The floor is the least-served busy tenant; with nobody busy it is the highest
        counter seen, so a quiet spell doesn't hand the next arrival priority over
        everyone who returns after it.
        """
        others = [self._v.get(t, 0.0) for t in busy_tenants if t != tenant_id]
        floor = min(others) if others else max(self._v.values(), default=0.0)
        vt = max(self._v.get(tenant_id, 0.0), floor)
        self._v[tenant_id] = vt
        return vt

    # -- accounting ------------------------------------------------------------
    def charge_tokens(
        self,
        tenant_id: str,
        *,
        hbm_cached: float = 0.0,
        host_h2d: float = 0.0,
        cold_prefill: float = 0.0,
        decode: float = 0.0,
    ) -> float:
        """Charge weighted tokens against `tenant_id`; returns the updated counter."""
        cost = (
            self.w_hbm_cached * float(hbm_cached)
            + self.w_host_h2d * float(host_h2d)
            + self.w_cold_prefill * float(cold_prefill)
            + self.w_decode * float(decode)
        )
        vt = self._v.get(tenant_id, 0.0) + cost
        self._v[tenant_id] = vt
        return vt

    # -- queueing ---------------------------------------------------------------
    def submit(
        self,
        request_id: str,
        tenant_id: str = "default",
        *,
        session_id: Optional[str] = None,
        prompt_tokens: int = 0,
    ) -> FairRequest:
        """Queue a request; lift `V` to the min backlogged `V` if the tenant was idle."""
        tenant_id = str(tenant_id or "default")
        if self.inflight_count(tenant_id) == 0:
            floor = self._min_active_v(exclude=tenant_id)
            if self._v.get(tenant_id, 0.0) < floor:
                self._v[tenant_id] = floor
        req = FairRequest(
            request_id=str(request_id),
            tenant_id=tenant_id,
            session_id=session_id,
            prompt_tokens=int(prompt_tokens),
            seq=self._seq,
        )
        self._seq += 1
        self._pending.append(req)
        return req

    def pop_next_fair_request(self) -> Optional[FairRequest]:
        if not self._pending:
            return None
        overdue = [r for r in self._pending if r.skips >= self.max_skips]
        if overdue:
            pick = min(overdue, key=lambda r: (-r.skips, r.seq))
        else:
            pick = min(self._pending, key=lambda r: (self._v.get(r.tenant_id, 0.0), r.seq))
        self._pending.remove(pick)
        for r in self._pending:
            r.skips += 1
        self._active[pick.tenant_id] = self._active.get(pick.tenant_id, 0) + 1
        return pick

    def complete_request(self, request: Union[FairRequest, str]) -> None:
        """Move a request from active back to nowhere (frees tenant capacity)."""
        tenant_id = request.tenant_id if isinstance(request, FairRequest) else str(request)
        cur = self._active.get(tenant_id, 0)
        if cur <= 1:
            self._active.pop(tenant_id, None)
        else:
            self._active[tenant_id] = cur - 1

    # -- preemption ---------------------------------------------------------------
    def select_preemption_victim(
        self,
        candidates: Iterable[Union[PreemptionCandidate, Mapping[str, Any], Any]],
        *,
        pinned_session: Optional[str] = None,
    ) -> Optional[PreemptionCandidate]:
        """Pick the session to preempt for zero-drop preemption.

        Highest `V[tenant]` wins; ties break toward fewest uncommitted decode tokens
        (youngest work), then `session_id` for determinism. Pinned sessions are never
        picked. `candidates` may be `PreemptionCandidate`s, mappings, or duck-typed
        objects with `session_id` / `tenant_id` / `uncommitted_tokens` attributes.
        """
        cands = [c for c in (_as_candidate(c) for c in candidates)]
        cands = [
            c
            for c in cands
            if not c.pinned and (pinned_session is None or c.session_id != pinned_session)
        ]
        if not cands:
            return None
        return min(
            cands,
            key=lambda c: (-self._v.get(c.tenant_id, 0.0), c.uncommitted_tokens, c.session_id),
        )


# ===========================================================================
# 2. Ragged packed prefill
# ===========================================================================
@dataclass(frozen=True)
class RaggedPrefillRequest:
    """One session's chunk to pack into a shared prefill forward pass.

    Attributes:
        session_id: scheduler session id.
        slot_id: KV slot index for the session.
        token_ids: tokens to prefill in this chunk.
        start_pos: logical position of token 0 (`start_pos == len(cached)`).
        page_table: logical page -> physical page for this session; identity mapping if None.
        prompt_total_tokens: total prompt length (for `completes_prompt`); defaults to
            `start_pos + len(token_ids)`.
        align_to_page_boundary: when True, this session's slice in the packed buffer starts
            at a multiple of `page_size` (pad tokens are inserted before it).
    """

    session_id: str
    slot_id: int
    token_ids: Sequence[int]
    start_pos: int = 0
    page_table: Optional[Sequence[int]] = None
    prompt_total_tokens: Optional[int] = None
    align_to_page_boundary: bool = True


@dataclass(frozen=True)
class RaggedSessionSlice:
    """Location of one session's tokens inside the packed buffer."""

    session_id: str
    start_idx: int
    count: int
    last_idx: int
    completes_prompt: bool


@dataclass(frozen=True)
class RaggedPrefillBatchV3:
    """Packed inputs for one ragged multi-session prefill forward pass."""

    tok_ids: np.ndarray           # (1, Q) int32
    q_positions: np.ndarray       # (1, Q) int32, per-session monotonic
    token_slot_ids: np.ndarray    # (1, Q) int32, 0 on pad
    segment_ids: np.ndarray       # (1, Q) int32, 0..K-1, -1 on pad
    write_phys: np.ndarray        # (1, Q) int32
    write_offs: np.ndarray        # (1, Q) int32
    valid_tok_mask: np.ndarray  # (1, Q) bool
    n_valid_total: int
    segment_causal_mask: np.ndarray  # (Q, Q) bool
    session_slices: tuple[RaggedSessionSlice, ...]
    padded_chunk: int
    n_sessions: int
    max_total_tokens: int
    skipped_sessions: tuple[str, ...]
    page_size: int

    def to_batched_chunks_result(
        self, next_tokens: Sequence[Optional[int]]
    ) -> list[tuple[int, Optional[int]]]:
        """Adapt to the `list[tuple[int, int | None]]` contract expected from
        `engine.prefill_batched_chunks(...)` by `AsyncLiveTPUv3Scheduler`.

        `next_tokens[i]` is the sampled first token for slice `i` (or None for
        non-completing slices). Every entry is `(chunk_n, first_tok_or_None)`.
        """
        if len(next_tokens) != len(self.session_slices):
            raise ValueError(
                f"next_tokens has {len(next_tokens)} entries for "
                f"{len(self.session_slices)} session slices"
            )
        out: list[tuple[int, Optional[int]]] = []
        for sl, tok in zip(self.session_slices, next_tokens):
            if sl.completes_prompt and tok is not None:
                out.append((sl.count, int(tok)))
            else:
                out.append((sl.count, None))
        return out


def _bucket_for(n: int, buckets: Sequence[int] = RAGGED_PREFILL_BUCKETS) -> int:
    ordered = tuple(sorted(set(int(b) for b in buckets)))
    for b in ordered:
        if n <= b:
            return b
    return ordered[-1]


def dynamic_ragged_prefill_token_budget_v3(
    requests: Sequence[RaggedPrefillRequest],
    *,
    max_total_tokens: int = 2048,
    has_active_decode: bool = True,
    active_decode_count: int = 1,
    previous_token_budget: Optional[int] = None,
    smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    itl_budget_ms: Optional[float] = None,
    decode_step_ms: Optional[float] = None,
    cost_model: Optional[QuadraticPrefillCostModel] = None,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
) -> int:
    """Compute an SGLang context-depth-aware warm token budget for a ragged prefill batch.

    Uses the deepest non-empty request's `start_pos` as the KV scan depth `L` so a single ragged
    forward pass never violates the active decode ITL SLO on 200K-300K prompts while allowing full
    `2048`-token chunks when decode is idle.
    """
    if max_total_tokens < 1:
        raise ValueError(f"max_total_tokens must be >= 1, got {max_total_tokens}")
    deepest_pos = max((max(0, int(r.start_pos)) for r in requests if len(r.token_ids) > 0), default=0)
    return compute_dynamic_prefill_chunk_budget(
        deepest_pos,
        has_active_decode=bool(has_active_decode),
        active_decode_count=max(0, int(active_decode_count)) if has_active_decode else 0,
        base_budget=min(int(max_total_tokens), int(RAGGED_PREFILL_BUCKETS[-1])),
        previous_budget=previous_token_budget,
        smooth_factor=smooth_factor,
        itl_budget_ms=itl_budget_ms,
        decode_step_ms=decode_step_ms,
        cost_model=cost_model,
        warm_buckets=warm_buckets,
    )


def pack_ragged_prefill_chunks_v3(
    requests: Sequence[RaggedPrefillRequest],
    *,
    max_total_tokens: int = 2048,
    page_size: int = 1024,
    has_active_decode: bool = False,
    active_decode_count: int = 0,
    previous_token_budget: Optional[int] = None,
    smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    itl_budget_ms: Optional[float] = None,
    decode_step_ms: Optional[float] = None,
    cost_model: Optional[QuadraticPrefillCostModel] = None,
    allow_chunk_truncation: bool = False,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
) -> RaggedPrefillBatchV3:
    """Pack up to `max_total_tokens` tokens from `requests` into one ragged prefill batch.

    Requests are packed greedily in input order; ones that do not fit within
    `max_total_tokens` are returned in `skipped_sessions` for the next step (or truncated
    in-place to the remaining budget when `allow_chunk_truncation=True`). When
    `has_active_decode=True` (or `active_decode_count > 0`), dynamically clamps the packing
    budget to a context-depth-safe warm hardware bucket in `warm_buckets`.
    """
    if max_total_tokens < 1:
        raise ValueError(f"max_total_tokens must be >= 1, got {max_total_tokens}")
    if page_size < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")

    active_dec = bool(has_active_decode) or int(active_decode_count) > 0
    if active_dec:
        eff_dec_count = max(1, int(active_decode_count))
        effective_max_total = dynamic_ragged_prefill_token_budget_v3(
            requests,
            max_total_tokens=max_total_tokens,
            has_active_decode=True,
            active_decode_count=eff_dec_count,
            previous_token_budget=previous_token_budget,
            smooth_factor=smooth_factor,
            itl_budget_ms=itl_budget_ms,
            decode_step_ms=decode_step_ms,
            cost_model=cost_model,
            warm_buckets=warm_buckets,
        )
        max_bucket = min(int(max_total_tokens), effective_max_total, RAGGED_PREFILL_BUCKETS[-1])
        pad_buckets: Sequence[int] = warm_buckets
    else:
        effective_max_total = int(max_total_tokens)
        max_bucket = min(effective_max_total, RAGGED_PREFILL_BUCKETS[-1])
        pad_buckets = RAGGED_PREFILL_BUCKETS

    # Place greedily: alignment padding comes from the pad region, not the budget.
    placements: list[tuple[RaggedPrefillRequest, int, int]] = []
    skipped: list[str] = []
    cursor = 0
    total = 0
    for req in requests:
        n = len(req.token_ids)
        if n == 0:
            skipped.append(req.session_id)
            continue
        start = cursor
        if req.align_to_page_boundary:
            start = -(-cursor // page_size) * page_size
        take = n
        if start + take > max_bucket:
            if cursor + take <= max_bucket:
                # Alignment overflowed but the raw tokens fit; place unaligned.
                start = cursor
            elif allow_chunk_truncation and cursor < max_bucket:
                if start >= max_bucket:
                    start = cursor
                take = max_bucket - start
            else:
                skipped.append(req.session_id)
                continue
        if take <= 0:
            skipped.append(req.session_id)
            continue
        placements.append((req, start, take))
        cursor = start + take
        total += take

    padded = _bucket_for(max(cursor, 1), buckets=pad_buckets)

    tok = np.zeros((1, padded), dtype=np.int32)
    qpos = np.zeros((1, padded), dtype=np.int32)
    slots = np.zeros((1, padded), dtype=np.int32)
    seg = np.full((1, padded), -1, dtype=np.int32)
    wp = np.zeros((1, padded), dtype=np.int32)
    wo = np.zeros((1, padded), dtype=np.int32)
    vmask = np.zeros((1, padded), dtype=bool)

    slices: list[RaggedSessionSlice] = []
    for seg_id, (req, start, take) in enumerate(placements):
        end = start + take
        tok[0, start:end] = np.asarray(req.token_ids[:take], dtype=np.int32)
        qpos[0, start:end] = np.arange(req.start_pos, req.start_pos + take, dtype=np.int32)
        slots[0, start:end] = int(req.slot_id)
        seg[0, start:end] = seg_id
        vmask[0, start:end] = True

        page_table = req.page_table
        for j in range(take):
            gpos = req.start_pos + j
            logical_page = gpos // page_size
            if page_table is None:
                phys = logical_page
            else:
                if logical_page >= len(page_table):
                    raise ValueError(
                        f"page_table for session {req.session_id!r} has {len(page_table)} entries, "
                        f"need logical page {logical_page} for position {gpos}"
                    )
                phys = int(page_table[logical_page])
            wp[0, start + j] = phys
            wo[0, start + j] = gpos % page_size

        prompt_total = (
            req.prompt_total_tokens
            if req.prompt_total_tokens is not None
            else req.start_pos + len(req.token_ids)
        )
        slices.append(
            RaggedSessionSlice(
                session_id=req.session_id,
                start_idx=start,
                count=take,
                last_idx=end - 1,
                completes_prompt=req.start_pos + take >= prompt_total,
            )
        )

    seg_1d = seg[0]
    both_valid = seg_1d >= 0
    same = seg_1d[:, None] == seg_1d[None, :]
    causal = qpos[0][None, :] <= qpos[0][:, None]
    segment_causal_mask = (same & both_valid[:, None] & both_valid[None, :] & causal).astype(bool)

    return RaggedPrefillBatchV3(
        tok_ids=tok,
        q_positions=qpos,
        token_slot_ids=slots,
        segment_ids=seg,
        write_phys=wp,
        write_offs=wo,
        valid_tok_mask=vmask,
        n_valid_total=int(vmask.sum()),
        segment_causal_mask=segment_causal_mask,
        session_slices=tuple(slices),
        padded_chunk=padded,
        n_sessions=len(slices),
        max_total_tokens=effective_max_total,
        skipped_sessions=tuple(skipped),
        page_size=page_size,
    )


# ===========================================================================
# 3. Batch-aware speculative draft controller
# ===========================================================================
def expected_accepted_tokens(draft_k: int, alpha: float) -> float:
    """Expected tokens per step: `1` (bonus token) + `sum_{i=1..k} alpha**i`."""
    alpha = min(max(float(alpha), 0.0), 1.0)
    return 1.0 + sum(alpha**i for i in range(1, int(draft_k) + 1))


class BatchAwareDraftControllerV3:
    """Picks `draft_k` in `(0, 1, 3, 7)` (verify widths `1/2/4/8`) by expected goodput.

    Goodput model: `B * expected_accepted_tokens(draft_k, alpha) / step_ms`, where

        step_ms = overhead_ms + weight_read_ms
                + B * max_seq_len * kv_bytes_per_token / kv_bandwidth * 1e3
                + B * verify_q * flops_per_token / (effective_tflops * 1e12) * 1e3

    `weight_read_ms` dominates at small `B`; once `B * verify_q` is large enough the
    W4A8 MoE crosses into the compute-bound MXU regime and a smaller horizon wins.

    Hysteresis: the controller keeps `current_draft_k` and switches to a better
    candidate only when its goodput beats the current choice by more than the
    relative `hysteresis` margin, preventing step-to-step oscillation.
    """

    DRAFT_CHOICES: tuple[int, ...] = (0, 1, 3, 7)
    VERIFY_Q: Dict[int, int] = {0: 1, 1: 2, 3: 4, 7: 8}

    def __init__(
        self,
        *,
        hysteresis: float = 0.05,
        ema_alpha: float = 0.3,
        overhead_ms: float = 0.5,
        weight_read_ms: float = 8.0,
        kv_bytes_per_token: float = 20_480.0,
        kv_bandwidth_bps: float = 6.0e12,
        flops_per_token: float = 1.5e11,
        effective_flops_per_s: float = 9.0e14,
        initial_draft_k: int = 7,
    ) -> None:
        if not (0.0 <= hysteresis < 1.0):
            raise ValueError(f"hysteresis must be in [0, 1), got {hysteresis}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if initial_draft_k not in self.DRAFT_CHOICES:
            raise ValueError(f"initial_draft_k must be one of {self.DRAFT_CHOICES}")
        self.hysteresis = float(hysteresis)
        self.ema_alpha = float(ema_alpha)
        self.overhead_ms = float(overhead_ms)
        self.weight_read_ms = float(weight_read_ms)
        self.kv_bytes_per_token = float(kv_bytes_per_token)
        self.kv_bandwidth_bps = float(kv_bandwidth_bps)
        self.flops_per_token = float(flops_per_token)
        self.effective_flops_per_s = float(effective_flops_per_s)
        self.current_draft_k = int(initial_draft_k)
        self._alpha_ema: Optional[float] = None

    # -- cost model -----------------------------------------------------------
    def estimated_step_ms(self, batch_size: int, verify_q: int, max_seq_len: int) -> float:
        b = max(1, int(batch_size))
        vq = max(1, int(verify_q))
        seq = max(1, int(max_seq_len))
        ms = self.overhead_ms + self.weight_read_ms
        ms += b * seq * self.kv_bytes_per_token / self.kv_bandwidth_bps * 1e3
        ms += b * vq * self.flops_per_token / self.effective_flops_per_s * 1e3
        return ms

    def goodput(self, batch_size: int, draft_k: int, alpha: float, max_seq_len: int) -> float:
        verify_q = self.VERIFY_Q[int(draft_k)]
        step = self.estimated_step_ms(batch_size, verify_q, max_seq_len)
        if step <= 0.0:
            return 0.0
        return batch_size * expected_accepted_tokens(draft_k, alpha) / step

    # -- acceptance EMA ----------------------------------------------------------
    @property
    def acceptance_rate(self) -> Optional[float]:
        return self._alpha_ema

    def update_acceptance(self, accepted: int, drafted: int) -> float:
        sample = 0.0 if drafted <= 0 else min(1.0, max(0.0, accepted / drafted))
        if self._alpha_ema is None:
            self._alpha_ema = sample
        else:
            self._alpha_ema = self.ema_alpha * sample + (1.0 - self.ema_alpha) * self._alpha_ema
        return self._alpha_ema

    # -- selection ----------------------------------------------------------------
    def select(
        self,
        active_batch_size: int,
        max_seq_len: int,
        alpha: Optional[float] = None,
    ) -> int:
        """Return the chosen `draft_k`, applying hysteresis against the current choice."""
        if alpha is None:
            alpha = self._alpha_ema if self._alpha_ema is not None else 0.8
        alpha = min(max(float(alpha), 0.0), 1.0)
        batch = max(1, int(active_batch_size))
        seq_len = max(1, int(max_seq_len))

        scores = {k: self.goodput(batch, k, alpha, seq_len) for k in self.DRAFT_CHOICES}
        best = max(self.DRAFT_CHOICES, key=lambda k: scores[k])
        current = self.current_draft_k
        if best != current:
            if scores[best] > scores[current] * (1.0 + self.hysteresis):
                self.current_draft_k = best
            # else: keep current (hysteresis band)
        return self.current_draft_k

    def reset(self) -> None:
        self.current_draft_k = 7
        self._alpha_ema = None
