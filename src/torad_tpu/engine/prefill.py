"""Multi-session batched chunked-prefill planner & tensor builder for TPU v5p-8.

Eliminates serial `B=1` prefill queueing stalls when 2-24 concurrent sessions return from tool
calls simultaneously:
  - Packs `2..4` sessions' next prefill chunks (`<= 512` tokens each) into ONE `(B=4, Q in {256, 512})`
    `logits_mode="last"` forward pass — amortizing 100% of the 35 GB W8A8 dense + W4A8 MoE weight
    reads across all sessions while adding at most 2 compiled HBM executables (`B=4, Q=256` & `B=4, Q=512`).
  - Preserves per-row monotonic `q_positions[b, j] = pos_b + j` (exact causal masking + 8-token
    `_compute_rel_bias_fast` alignment), `valid_batch[b]`, `valid_tok_mask[b, j]`, and `n_valid_arr[b]`
    so padded batch rows (`b >= n_act`) and padded token tails (`j >= n_valid_b`) activate zero MoE
    tiles and never touch KV/ShortConv/DSpark state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from torad_tpu.cache.paging.chunks import DEFAULT_PAGE_SIZE, plan_next_prefill_chunk

COALESCED_BATCH_SIZE: int = 4
COALESCED_Q_BUCKETS: tuple[int, ...] = (256, 512)


@dataclass(frozen=True)
class SessionPrefillSlicePlan:
    """Planned next chunk for one session participating in a batched prefill wave."""

    session_id: str
    slot_id: int
    pos: int
    n_valid: int
    padded_chunk: int
    total: int
    completes_prompt: bool
    temperature: float
    top_p: float


@dataclass(frozen=True)
class MultiSessionPaddedPrefillBatch:
    """Host-prepared `(b_pad, padded_chunk)` inputs for `_run_forward_raw(is_prefill=True, logits_mode='last')`."""

    slices: tuple[SessionPrefillSlicePlan, ...]
    b_pad: int
    padded_chunk: int
    page_bucket: int
    tok_ids: np.ndarray         # (b_pad, padded_chunk) int32
    q_positions: np.ndarray     # (b_pad, padded_chunk) int32
    slot_ids: np.ndarray        # (b_pad,) int32
    valid_batch: np.ndarray     # (b_pad,) bool
    valid_tok_mask: np.ndarray  # (b_pad, padded_chunk) bool
    n_valid_arr: np.ndarray     # (b_pad,) int32
    seq_lens: np.ndarray        # (b_pad,) int32
    block_tables: np.ndarray    # (b_pad, page_bucket) int32
    write_phys: np.ndarray      # (b_pad, padded_chunk) int32
    write_offs: np.ndarray      # (b_pad, padded_chunk) int32


def choose_coalesced_q_bucket(
    max_n_valid: int,
    *,
    q_buckets: tuple[int, ...] = COALESCED_Q_BUCKETS,
) -> int:
    for qb in q_buckets:
        if max_n_valid <= qb:
            return qb
    return q_buckets[-1]


def select_coalesced_prefill_group(
    candidates: Sequence[SessionPrefillSlicePlan],
    *,
    max_group_size: int = COALESCED_BATCH_SIZE,
    max_chunk_tokens: int = 512,
) -> tuple[list[SessionPrefillSlicePlan], list[SessionPrefillSlicePlan]]:
    """Partition `candidates` into `(coalesced_short_group, remaining_candidates)`.

    Interactive tool-return suffixes (`n_valid <= max_chunk_tokens`) are prioritized and grouped up to
    `max_group_size` (`4`) so they execute in ONE shared-weight TPU pass instead of waiting behind
    multi-page cold document prefills.
    """
    short: list[SessionPrefillSlicePlan] = []
    rest: list[SessionPrefillSlicePlan] = []
    for c in candidates:
        if c.n_valid <= max_chunk_tokens and len(short) < max_group_size:
            short.append(c)
        else:
            rest.append(c)
    return short, rest


def build_multi_session_padded_prefill_batch(
    slices: Sequence[SessionPrefillSlicePlan],
    prompt_tokens_by_sid: dict[str, Sequence[int] | np.ndarray],
    page_tables_by_sid: dict[str, Sequence[int] | np.ndarray],
    *,
    page_bucket: int,
    b_pad: int = COALESCED_BATCH_SIZE,
    q_buckets: tuple[int, ...] = COALESCED_Q_BUCKETS,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> MultiSessionPaddedPrefillBatch:
    """Pack `1..b_pad` session prefill slices into `(b_pad, padded_chunk)` numpy arrays."""
    n_act = len(slices)
    if n_act < 1 or n_act > b_pad:
        raise ValueError(f"Expected 1 <= len(slices) <= b_pad ({b_pad}), got {n_act}")
    max_nv = max(s.n_valid for s in slices)
    padded_chunk = choose_coalesced_q_bucket(max_nv, q_buckets=q_buckets)
    if max_nv > padded_chunk:
        raise ValueError(f"Slice n_valid={max_nv} exceeds max coalesced q_bucket={padded_chunk}")

    pb = max(1, int(page_bucket))
    tok_ids = np.zeros((b_pad, padded_chunk), dtype=np.int32)
    iota = np.arange(padded_chunk, dtype=np.int32)
    # Default monotonic positions on padded rows so `_compute_rel_bias_fast` invariant holds everywhere
    q_positions = np.broadcast_to(iota[None, :], (b_pad, padded_chunk)).copy()
    slot_ids = np.zeros((b_pad,), dtype=np.int32)
    valid_batch = np.zeros((b_pad,), dtype=np.bool_)
    valid_tok_mask = np.zeros((b_pad, padded_chunk), dtype=np.bool_)
    n_valid_arr = np.ones((b_pad,), dtype=np.int32)
    seq_lens = np.ones((b_pad,), dtype=np.int32)
    block_tables = np.zeros((b_pad, pb), dtype=np.int32)
    write_phys = np.zeros((b_pad, padded_chunk), dtype=np.int32)
    write_offs = np.zeros((b_pad, padded_chunk), dtype=np.int32)

    for i, sl in enumerate(slices):
        ptoks = prompt_tokens_by_sid[sl.session_id]
        ptable = page_tables_by_sid[sl.session_id]
        nv = int(sl.n_valid)
        pos = int(sl.pos)
        min_pages = (pos + nv + page_size - 1) // page_size
        if len(ptable) < min_pages:
            raise ValueError(
                f"Session {sl.session_id!r} page_table has {len(ptable)} pages, need >= {min_pages}"
            )
        if pb < min_pages:
            raise ValueError(
                f"page_bucket={pb} smaller than min_pages={min_pages} for session {sl.session_id!r}"
            )

        tok_ids[i, :nv] = np.asarray(ptoks[pos : pos + nv], dtype=np.int32)
        abs_pos = pos + iota
        q_positions[i] = abs_pos
        slot_ids[i] = int(sl.slot_id)
        valid_batch[i] = True
        valid_tok_mask[i, :nv] = True
        n_valid_arr[i] = nv
        seq_lens[i] = pos + nv

        pt_arr = np.asarray(ptable, dtype=np.int32)
        n_bt = min(pt_arr.shape[0], min_pages)
        block_tables[i, :n_bt] = pt_arr[:n_bt]

        logical_pages = abs_pos // page_size
        in_pt = logical_pages < pt_arr.shape[0]
        safe_lp = np.minimum(logical_pages, pt_arr.shape[0] - 1)
        write_phys[i] = np.where(in_pt, pt_arr[safe_lp], 0).astype(np.int32, copy=False)
        write_offs[i] = np.where(in_pt, abs_pos % page_size, 0).astype(np.int32, copy=False)

    return MultiSessionPaddedPrefillBatch(
        slices=tuple(slices),
        b_pad=b_pad,
        padded_chunk=padded_chunk,
        page_bucket=pb,
        tok_ids=tok_ids,
        q_positions=q_positions,
        slot_ids=slot_ids,
        valid_batch=valid_batch,
        valid_tok_mask=valid_tok_mask,
        n_valid_arr=n_valid_arr,
        seq_lens=seq_lens,
        block_tables=block_tables,
        write_phys=write_phys,
        write_offs=write_offs,
    )


def plan_session_prefill_slice(
    session_id: str,
    slot_id: int,
    pos: int,
    total: int,
    *,
    snapshot_target_pages: Any = (),
    align_to_page_boundary: bool = True,
    buckets: tuple[int, ...] = (16, 64, 256, 512, 1024, 2048),
    max_chunk_tokens: Optional[int] = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> SessionPrefillSlicePlan:
    """Compute one session's next chunk `(n_valid, completes_prompt)` respecting branch-point snapshots."""
    step_buckets = buckets
    if max_chunk_tokens is not None and max_chunk_tokens > 0:
        capped = tuple(b for b in step_buckets if b <= int(max_chunk_tokens))
        step_buckets = capped if capped else (min(step_buckets),)
    if (
        align_to_page_boundary
        and (pos % page_size == 0)
        and (((pos // page_size) + 1) in snapshot_target_pages)
        and (pos + page_size < total)
    ):
        le_page = tuple(b for b in step_buckets if b <= page_size)
        if le_page:
            step_buckets = le_page

    n_valid, padded_chunk = plan_next_prefill_chunk(
        pos,
        total,
        page_size=page_size,
        buckets=step_buckets,
        align_to_page_boundary=align_to_page_boundary,
    )
    return SessionPrefillSlicePlan(
        session_id=session_id,
        slot_id=slot_id,
        pos=pos,
        n_valid=n_valid,
        padded_chunk=padded_chunk,
        total=total,
        completes_prompt=(pos + n_valid >= total),
        temperature=float(temperature),
        top_p=float(top_p),
    )


__all__ = [
    "COALESCED_BATCH_SIZE",
    "COALESCED_Q_BUCKETS",
    "MultiSessionPaddedPrefillBatch",
    "SessionPrefillSlicePlan",
    "build_multi_session_padded_prefill_batch",
    "choose_coalesced_q_bucket",
    "plan_session_prefill_slice",
    "select_coalesced_prefill_group",
]
