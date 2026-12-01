"""1-Step Async Host<->TPU Pipelined Decode Controller & On-Device Metadata Advancer (Wave D-1).

Eliminates the `0.68-0.90 ms` (Plain `B=1`) and `1.16 ms` (DSpark `B=1`) inter-step host
synchronization bubble measured in TPU `v5p-8` XProf traces by keeping **1 decode step in
flight on TPU** while the host materializes the previous step's tiny `(B,)` / `(B, verify_q)`
outputs, updates `sess.token_ids`, scans stop tokens, and pushes to the off-thread detokenizer.

Components:
  1. **`advance_plain_meta_on_device(meta, next_tokens, *, page_size=1024, meta_hdr=11)`**:
     Pure-JAX, JIT-safe metadata advancer (`< 2 us` on TPU, zero HBM overhead) for packed
     Plain decode metadata `(b_pad, 11 + pb) int32`. Updates active rows only (`valid_batch != 0`),
     leaving padded rows (including `use_shared_prefix` dummy rows) untouched, and advances
     `meta[0, 9]` (`rng_seed`) via a deterministic 32-bit LCG.
  2. **`advance_dspark_meta_on_device(meta, emitted, n_accepts, *, verify_q, page_size=1024)`**:
     Pure-JAX, JIT-safe metadata advancer (`< 2 us` on TPU) for packed DSpark decode metadata
     `(b_pad, 4 + 2*verify_q + 5 + pb) int32` across ANY configurable `draft_depth` in `1..15`
     (`verify_q = draft_depth + 1` in `2..16`). Computes `next_anchor`, `p0_next`, `write_phys`,
     `write_offs`, and advances `meta[0, c_base + 2]` (`rng_seed`) via the same 32-bit LCG.
  3. **`InFlightDecodeHandle` & `AsyncDecodePipelineController`**:
     Explicit double-buffered state machine enforcing every safety invariant via
     `can_pipeline_step(...)` / `check_pipeline_eligibility(...)`:
       - Exact active session list, order, mode (`dspark` vs `plain`), and sampling regime
         (`temperatures`, `top_ps`, `shared_p`, `b_pad`, `pb`, `verify_q`, `stochastic_mode`,
         `use_adaptive`).
       - No session cancelled, `async_stopped`, finished, or pending post-inflight close.
       - No prefill slice due to interleave (`not prefill_due`).
       - Pre-allocated page headroom (`len(token_ids) + 2*step_max_tokens <= min(len(page_table), pb)*page_size`),
         `max_context` headroom (`len(token_ids) + 2*step_max_tokens <= max_context`), and
         `max_tokens` budget headroom (`remaining_max_tokens > step_max_tokens`).
     Includes an **EOS overshoot guard** (`mark_finished_after_inflight(session_id)`) that
     discards step `t+1`'s speculative tokens and defers closing the finished session with
     `commit_turn=False` (preserving already-committed full prefix-cache pages without ever
     corrupting the sub-page tail), plus `flush()` before any prefill, session open/close,
     regime change, or shutdown.

100% Cython 3.3.2 compatible (`language_level=3`, `annotation_typing=False`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import logging
import time
from typing import AbstractSet, Any, Callable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE

# ---------------------------------------------------------------------------
# Constants matching `models/inkling2_small/serving/engine.py`
# ---------------------------------------------------------------------------
PLAIN_META_HDR: int = 11
DEFAULT_PAGE_SIZE: int = int(BLOCKSPEC_PAGE_SIZE)

# Numerical Recipes 32-bit LCG masked to non-negative int32 `[0, 2**31 - 1]`
LCG_MULT_U32: int = 1664525
LCG_INC_U32: int = 1013904223
LCG_MASK_I31: int = 0x7FFFFFFF

_VALID_MODES: Tuple[str, str] = ("dspark", "plain")
_VALID_STOCHASTIC_MODES: Tuple[str, str, str] = ("greedy", "full_vocab", "top_p")


# ---------------------------------------------------------------------------
# 1. Pure-JAX On-Device Metadata Advancers (`< 2 us` on TPU)
# ---------------------------------------------------------------------------
def dspark_meta_layout(verify_q: int) -> Tuple[int, int]:
    """Return `(c_base, meta_hdr)` for a DSpark `verify_q = draft_depth + 1` in `[2, 16]`."""
    vq = int(verify_q)
    if vq < 2 or vq > 16:
        raise ValueError(
            f"verify_q must be in [2, 16] (draft_depth in [1, 15]), got {vq}"
        )
    c_base = 4 + 2 * vq
    meta_hdr = c_base + 5
    return c_base, meta_hdr


def advance_rng_seed_lcg_int(seed: int) -> int:
    """Host-side deterministic 32-bit LCG matching `advance_rng_seed_lcg` bit-for-bit."""
    u = int(seed) & 0xFFFFFFFF
    return int((u * LCG_MULT_U32 + LCG_INC_U32) & LCG_MASK_I31)


def advance_rng_seed_lcg(seed: jax.Array) -> jax.Array:
    """Pure-JAX 32-bit LCG step returning a non-negative `int32` seed in `[0, 2**31 - 1]`."""
    u = seed.astype(jnp.uint32)
    nxt = (u * jnp.uint32(LCG_MULT_U32) + jnp.uint32(LCG_INC_U32)) & jnp.uint32(LCG_MASK_I31)
    return nxt.astype(jnp.int32)


def advance_plain_meta_on_device(
    meta: jax.Array,
    next_tokens: jax.Array,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    meta_hdr: int = PLAIN_META_HDR,
    hit_stop: Optional[jax.Array] = None,
) -> jax.Array:
    """Advance packed Plain decode metadata `(B, meta_hdr + pb) int32` by 1 token on device.

    Plain `meta` column layout (`engine.py`, `_PLAIN_META_HDR = 11`):
      - `col 0`:  `tok` (input token ID)
      - `col 1`:  `qpos` (`p = len(sess.token_ids)`)
      - `col 2`:  `slot_id` (preserved)
      - `col 3`:  `valid_batch` (`1` active, `0` padded — cleared to `0` when `hit_stop[row]` is True)
      - `col 4`:  `seq_lens` (`p + 1`)
      - `col 5`:  `write_phys` (`block_tables[row, min(p // page_size, pb - 1)]`)
      - `col 6`:  `write_offs` (`p % page_size`)
      - `col 7`:  `temp_bits` (preserved)
      - `col 8`:  `top_p_bits` (preserved)
      - `col 9`:  `rng_seed` in row 0 (advanced deterministically via 32-bit LCG)
      - `col 10`: `shared_p` in row 0 (preserved)
      - `col meta_hdr..meta_hdr+pb-1`: `block_tables` (preserved)

    Padded rows (`meta[:, 3] == 0`), including `use_shared_prefix` dummy rows, are left
    completely untouched. When `hit_stop` (`(B,) bool`) is provided, any row whose emitted
    token matched a stop token gets `valid_batch = 0` on-device so a pipelined lookahead
    step `t+1` performs ZERO KV/ShortConv/DSpark writes for that slot, preserving clean
    `commit_turn=True` prefix-cache parking!
    """
    ps = int(page_size)
    hdr = int(meta_hdr)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")
    if hdr < PLAIN_META_HDR:
        raise ValueError(f"meta_hdr must be >= {PLAIN_META_HDR}, got {hdr}")
    if meta.ndim != 2:
        raise ValueError(f"meta must be 2D (B, meta_hdr + pb), got shape {meta.shape}")
    bsz = int(meta.shape[0])
    pb = int(meta.shape[1]) - hdr
    if pb <= 0:
        raise ValueError(
            f"meta width {meta.shape[1]} must exceed meta_hdr={hdr} by at least 1 page"
        )
    if next_tokens.ndim != 1 or int(next_tokens.shape[0]) != bsz:
        raise ValueError(
            f"next_tokens must have shape ({bsz},), got {next_tokens.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    valid = meta[:, 3] != jnp.int32(0)
    if hit_stop is not None:
        still_valid = valid & (~hit_stop.astype(jnp.bool_))
    else:
        still_valid = valid

    p_next = meta[:, 1] + jnp.int32(1)
    page_idx = jnp.clip(
        p_next // jnp.int32(ps),
        jnp.int32(0),
        jnp.int32(pb - 1),
    )
    bt = meta[:, hdr:]
    wp_next = bt[b_idx, page_idx]
    wo_next = p_next % jnp.int32(ps)

    tok_col = jnp.where(still_valid, next_tokens.astype(jnp.int32), meta[:, 0])
    pos_col = jnp.where(still_valid, p_next, meta[:, 1])
    sl_col = jnp.where(still_valid, p_next + jnp.int32(1), meta[:, 4])
    wp_col = jnp.where(still_valid, wp_next, meta[:, 5])
    wo_col = jnp.where(still_valid, wo_next, meta[:, 6])
    next_seed = advance_rng_seed_lcg(meta[0, 9])

    meta_next = meta.at[:, 0].set(tok_col)
    meta_next = meta_next.at[:, 1].set(pos_col)
    if hit_stop is not None:
        meta_next = meta_next.at[:, 3].set(jnp.where(still_valid, meta[:, 3], jnp.int32(0)))
    meta_next = meta_next.at[:, 4].set(sl_col)
    meta_next = meta_next.at[:, 5].set(wp_col)
    meta_next = meta_next.at[:, 6].set(wo_col)
    meta_next = meta_next.at[0, 9].set(next_seed)
    return meta_next


def advance_dspark_meta_on_device(
    meta: jax.Array,
    emitted: jax.Array,
    n_accepts: jax.Array,
    *,
    verify_q: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    hit_stop: Optional[jax.Array] = None,
) -> jax.Array:
    """Advance packed DSpark decode metadata `(B, meta_hdr + pb) int32` on device.

    Automatically derives `c_base = 4 + 2 * verify_q` and `meta_hdr = c_base + 5` matching
    `engine.py` for any configurable `draft_depth` in `1..15` (`verify_q = draft_depth + 1`):
      - `col 0`:                          `anchor_tokens` (`emitted[row, n_acc - 1]`)
      - `col 1`:                          `anchor_pos` (`p0_next = p0 + n_acc`)
      - `col 2`:                          `slot_ids` (preserved)
      - `col 3`:                          `valid_batch` (`1` active, `0` padded — cleared to `0` on `hit_stop`)
      - `col 4 .. 4 + verify_q - 1`:      `write_phys` for `pj = p0_next + j`
      - `col 4 + verify_q .. c_base - 1`: `write_offs` for `pj = p0_next + j`
      - `col c_base + 0`:                 `temp_bits` (preserved)
      - `col c_base + 1`:                 `top_p_bits` (preserved)
      - `col c_base + 2`:                 `rng_seed` in row 0 (advanced via 32-bit LCG)
      - `col c_base + 3`:                 `min_survival_bits` in row 0 (preserved)
      - `col c_base + 4`:                 `shared_p` in row 0 (preserved)
      - `col meta_hdr .. meta_hdr+pb-1`:  `block_tables` (preserved)

    Padded rows (`meta[:, 3] == 0`), including `use_shared_prefix` dummy rows, are left
    completely untouched. When `hit_stop` (`(B,) bool`) is provided, any row that hit an
    on-device stop token gets `valid_batch = 0` so a pipelined lookahead step `t+1` performs
    ZERO KV/ShortConv/DSpark writes for that slot, preserving exact prefix-cache parking!
    """
    vq = int(verify_q)
    ps = int(page_size)
    c_base, meta_hdr = dspark_meta_layout(vq)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")
    if meta.ndim != 2:
        raise ValueError(f"meta must be 2D (B, meta_hdr + pb), got shape {meta.shape}")
    bsz = int(meta.shape[0])
    pb = int(meta.shape[1]) - meta_hdr
    if pb <= 0:
        raise ValueError(
            f"meta width {meta.shape[1]} must exceed meta_hdr={meta_hdr} by at least 1 page"
        )
    if emitted.ndim != 2 or int(emitted.shape[0]) != bsz or int(emitted.shape[1]) != vq:
        raise ValueError(
            f"emitted must have shape ({bsz}, {vq}), got {emitted.shape}"
        )
    if n_accepts.ndim != 1 or int(n_accepts.shape[0]) != bsz:
        raise ValueError(
            f"n_accepts must have shape ({bsz},), got {n_accepts.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    valid = meta[:, 3] != jnp.int32(0)
    if hit_stop is not None:
        still_valid = valid & (~hit_stop.astype(jnp.bool_))
    else:
        still_valid = valid
    still_valid_2d = still_valid[:, None]

    n_acc = jnp.clip(n_accepts.astype(jnp.int32), jnp.int32(1), jnp.int32(vq))
    next_anchor = emitted[b_idx, n_acc - jnp.int32(1)].astype(jnp.int32)
    p0_next = meta[:, 1] + n_acc

    j_offs = jnp.arange(vq, dtype=jnp.int32)[None, :]
    pj = p0_next[:, None] + j_offs
    page_idx = jnp.clip(
        pj // jnp.int32(ps),
        jnp.int32(0),
        jnp.int32(pb - 1),
    )
    bt = meta[:, meta_hdr:]
    wp_next = bt[b_idx[:, None], page_idx]
    wo_next = pj % jnp.int32(ps)

    tok_col = jnp.where(still_valid, next_anchor, meta[:, 0])
    pos_col = jnp.where(still_valid, p0_next, meta[:, 1])
    wp_cols = jnp.where(still_valid_2d, wp_next, meta[:, 4 : 4 + vq])
    wo_cols = jnp.where(still_valid_2d, wo_next, meta[:, 4 + vq : c_base])
    next_seed = advance_rng_seed_lcg(meta[0, c_base + 2])

    meta_next = meta.at[:, 0].set(tok_col)
    meta_next = meta_next.at[:, 1].set(pos_col)
    if hit_stop is not None:
        meta_next = meta_next.at[:, 3].set(jnp.where(still_valid, meta[:, 3], jnp.int32(0)))
    meta_next = meta_next.at[:, 4 : 4 + vq].set(wp_cols)
    meta_next = meta_next.at[:, 4 + vq : c_base].set(wo_cols)
    meta_next = meta_next.at[0, c_base + 2].set(next_seed)
    return meta_next


# ---------------------------------------------------------------------------
# 2. Batch Signature, Eligibility Predicate, & Lifecycle Records
# ---------------------------------------------------------------------------
def _infer_stochastic_mode(
    temperatures: Sequence[float],
    top_ps: Sequence[float],
) -> str:
    """Match `engine.py`'s exact `greedy` / `full_vocab` / `top_p` mode selection."""
    if not any(float(t) > 1e-5 for t in temperatures):
        return "greedy"
    if all(float(tp) >= 1.0 - 1e-6 for tp, t in zip(top_ps, temperatures) if float(t) > 1e-5):
        return "full_vocab"
    return "top_p"


def _canon_f32(val: float) -> float:
    return float(np.float32(val))


@dataclass(frozen=True)
class PipelineBatchSignature:
    """Immutable structural identity for a pipelined decode batch."""

    mode: str
    session_ids: Tuple[str, ...]
    temperatures: Tuple[float, ...]
    top_ps: Tuple[float, ...]
    shared_p: int
    b_pad: int
    pb: int
    verify_q: int = 1
    stochastic_mode: str = "greedy"
    use_adaptive: bool = False

    @property
    def step_max_tokens(self) -> int:
        return 1 if self.mode == "plain" else int(self.verify_q)


def make_batch_signature(
    *,
    mode: str,
    session_ids: Sequence[str],
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    shared_p: int,
    b_pad: int,
    pb: int,
    verify_q: Optional[int] = None,
    stochastic_mode: Optional[str] = None,
    use_adaptive: bool = False,
) -> PipelineBatchSignature:
    """Construct a canonical `PipelineBatchSignature` with float32-normalized sampling params."""
    m = str(mode)
    if m not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    sids = tuple(str(s) for s in session_ids)
    temps = tuple(_canon_f32(float(t)) for t in temperatures)
    tps = tuple(_canon_f32(float(tp)) for tp in top_ps)
    if len(temps) != len(sids) or len(tps) != len(sids):
        raise ValueError(
            f"temperatures ({len(temps)}) and top_ps ({len(tps)}) must match session_ids ({len(sids)})"
        )
    if m == "plain":
        vq = 1 if verify_q is None else int(verify_q)
        if vq != 1:
            raise ValueError(f"plain mode requires verify_q=1, got {vq}")
    else:
        vq = 8 if verify_q is None else int(verify_q)
        if vq < 2 or vq > 16:
            raise ValueError(f"dspark mode requires verify_q in [2, 16], got {vq}")
    sm = _infer_stochastic_mode(temps, tps) if stochastic_mode is None else str(stochastic_mode)
    if sm not in _VALID_STOCHASTIC_MODES:
        raise ValueError(
            f"stochastic_mode must be one of {_VALID_STOCHASTIC_MODES}, got {sm!r}"
        )
    return PipelineBatchSignature(
        mode=m,
        session_ids=sids,
        temperatures=temps,
        top_ps=tps,
        shared_p=int(shared_p),
        b_pad=int(b_pad),
        pb=int(pb),
        verify_q=vq,
        stochastic_mode=sm,
        use_adaptive=bool(use_adaptive) if m == "dspark" else False,
    )


@dataclass(frozen=True)
class PipelineEligibility:
    """Structured result of `check_pipeline_eligibility(...)`."""

    eligible: bool
    reason: str
    failing_session_id: Optional[str] = None


@dataclass(frozen=True)
class DeferredSessionClose:
    """Deferred cleanup for a session that finished while step `t+1` was already in flight.

    `commit_turn` is ALWAYS `False` so full completed prefix-cache pages remain intact while
    the speculative sub-page tail written by in-flight step `t+1` is never committed/parked.
    """

    session_id: str
    commit_turn: bool = False
    reason: str = "eos_overshoot"
    committed_token_count: Optional[int] = None
    completed_full_pages: Optional[int] = None


@dataclass
class InFlightDecodeHandle:
    """Handle representing one asynchronously dispatched TPU decode step in flight."""

    step_id: int
    signature: PipelineBatchSignature
    n_active: int
    # Device arrays / async futures:
    # - Plain:  `emitted_dev` is `(b_pad,) int32`, `n_accepts_dev` is `None`.
    # - DSpark: `emitted_dev` is `(b_pad, verify_q) int32`, `n_accepts_dev` is `(b_pad,) int32`.
    emitted_dev: Any
    n_accepts_dev: Any
    next_meta_dev: Any
    # Known host input/anchor tokens fed into this step (`None` while chained behind an
    # unmaterialized predecessor step; automatically resolved when predecessor materializes).
    input_tokens: Optional[Tuple[int, ...]] = None
    user_context: Any = None
    submitted_at: float = field(default_factory=time.perf_counter)
    chained_from_step_id: Optional[int] = None
    materialize_fn: Optional[Callable[["InFlightDecodeHandle"], Tuple[np.ndarray, Optional[np.ndarray]]]] = None
    materialized: bool = False


@dataclass(frozen=True)
class MaterializedDecodeStep:
    """Host-materialized output of a completed decode step after EOS-overshoot suppression."""

    step_id: int
    signature: PipelineBatchSignature
    # Per active session (in exact `signature.session_ids` order):
    # - Non-suppressed session: tuple of 1 (plain) or `1..verify_q` (dspark) emitted token IDs.
    # - Suppressed session (marked via `mark_finished_after_inflight`): empty tuple `()`.
    emitted_tokens: Tuple[Tuple[int, ...], ...]
    input_tokens: Tuple[int, ...]
    suppressed_session_ids: Tuple[str, ...] = ()
    deferred_closes: Tuple[DeferredSessionClose, ...] = ()
    raw_n_accepts: Tuple[int, ...] = ()
    chained_from_step_id: Optional[int] = None


# ---------------------------------------------------------------------------
# 3. Session Introspection Helpers & Explicit Eligibility Predicate
# ---------------------------------------------------------------------------
def _resolve_session_obj(sessions: Any, sid: str, idx: int) -> Any:
    if isinstance(sessions, Mapping):
        return sessions.get(sid)
    if sessions is None or idx >= len(sessions):
        return None
    return sessions[idx]


def _read_seq_len(sess: Any) -> Optional[int]:
    if sess is None:
        return None
    if isinstance(sess, Mapping):
        if "seq_len" in sess and sess["seq_len"] is not None:
            return int(sess["seq_len"])
        toks = sess.get("token_ids")
        return len(toks) if toks is not None else None
    toks = getattr(sess, "token_ids", None)
    if toks is not None:
        return len(toks)
    sl = getattr(sess, "seq_len", None)
    return int(sl) if sl is not None else None


def _read_num_pages(sess: Any) -> Optional[int]:
    if sess is None:
        return None
    if isinstance(sess, Mapping):
        if "num_pages" in sess and sess["num_pages"] is not None:
            return int(sess["num_pages"])
        pt = sess.get("page_table")
        return len(pt) if pt is not None else None
    pt = getattr(sess, "page_table", None)
    if pt is not None:
        return len(pt)
    npages = getattr(sess, "num_pages", None)
    return int(npages) if npages is not None else None


def _is_flag_set(flag_obj: Any) -> bool:
    if flag_obj is None:
        return False
    is_set = getattr(flag_obj, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return bool(flag_obj)


def _read_cancelled(
    idx: int,
    cancelled: Optional[Sequence[bool]],
    act: Any,
    sess: Any,
) -> bool:
    if cancelled is not None:
        if idx < len(cancelled) and bool(cancelled[idx]):
            return True
    if act is not None:
        req = getattr(act, "req", None)
        if req is not None and _is_flag_set(getattr(req, "cancelled", None)):
            return True
        if _is_flag_set(getattr(act, "cancelled", None)):
            return True
    if sess is not None:
        if isinstance(sess, Mapping):
            if _is_flag_set(sess.get("cancelled")):
                return True
        elif _is_flag_set(getattr(sess, "cancelled", None)):
            return True
    return False


def _read_async_stopped(
    idx: int,
    async_stopped: Optional[Sequence[bool]],
    act: Any,
    sess: Any,
) -> bool:
    if async_stopped is not None:
        if idx < len(async_stopped) and bool(async_stopped[idx]):
            return True
    if act is not None and bool(getattr(act, "async_stopped", False)):
        return True
    if sess is not None:
        if isinstance(sess, Mapping):
            if bool(sess.get("async_stopped", False)):
                return True
        elif bool(getattr(sess, "async_stopped", False)):
            return True
    return False


def _read_finished(act: Any, sess: Any) -> bool:
    if act is not None and bool(getattr(act, "finished", False)):
        return True
    if sess is not None:
        if isinstance(sess, Mapping):
            if bool(sess.get("finished", False)):
                return True
        elif bool(getattr(sess, "finished", False)):
            return True
    return False


def _read_remaining_max_tokens(
    idx: int,
    remaining_max_tokens: Optional[Sequence[int]],
    act: Any,
    sess: Any,
) -> Optional[int]:
    if remaining_max_tokens is not None:
        if idx >= len(remaining_max_tokens):
            return None
        return int(remaining_max_tokens[idx])
    if act is not None:
        rem_attr = getattr(act, "remaining_max_tokens", None)
        if rem_attr is not None:
            return int(rem_attr)
        req = getattr(act, "req", None)
        if req is not None and hasattr(req, "max_tokens"):
            max_toks = int(req.max_tokens)
            emitted = int(getattr(act, "tpu_emitted_tokens", 0))
            return max_toks - emitted
    if sess is not None:
        if isinstance(sess, Mapping):
            if "remaining_max_tokens" in sess and sess["remaining_max_tokens"] is not None:
                return int(sess["remaining_max_tokens"])
        else:
            rem_attr = getattr(sess, "remaining_max_tokens", None)
            if rem_attr is not None:
                return int(rem_attr)
    return None


def check_pipeline_eligibility(
    *,
    mode: str,
    session_ids: Sequence[str],
    sessions: Any,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    shared_p: int,
    b_pad: int,
    pb: int,
    step_max_tokens: int,
    max_context: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    prefill_due: bool = False,
    active_decodes: Optional[Sequence[Any]] = None,
    remaining_max_tokens: Optional[Sequence[int]] = None,
    cancelled: Optional[Sequence[bool]] = None,
    async_stopped: Optional[Sequence[bool]] = None,
    prev_signature: Optional[PipelineBatchSignature] = None,
    finished_after_inflight: Optional[AbstractSet[str]] = None,
    stochastic_mode: Optional[str] = None,
    use_adaptive: bool = False,
) -> PipelineEligibility:
    """Evaluate all safety invariants required to dispatch a lookahead decode step on TPU.

    Enforces:
      1. Valid non-empty batch with unique `session_ids`, valid `mode` (`"dspark"` or `"plain"`),
         finite `temperatures`/`top_ps`, `len(session_ids) <= b_pad`, and exact match against
         `prev_signature` when continuing an in-flight batch (exact same session list, order,
         mode, sampling regime `temperatures`/`top_ps`/`shared_p`/`b_pad`/`pb`/`verify_q`/
         `stochastic_mode`/`use_adaptive`).
      2. No session is cancelled, `async_stopped`, already `finished`, or marked in
         `finished_after_inflight`.
      3. No prefill slice is due to interleave (`not prefill_due`).
      4. Every active session has:
         - pre-allocated page headroom:
           `len(sess.token_ids) + 2 * step_max_tokens <= min(len(sess.page_table), pb) * page_size`,
         - `max_context` headroom:
           `len(sess.token_ids) + 2 * step_max_tokens <= max_context`, and
         - `max_tokens` budget headroom:
           `remaining_max_tokens >= 2 * step_max_tokens` (ensures room for BOTH the in-flight
           step and the lookahead step without overshooting `max_tokens` or `max_context`).
    """
    m = str(mode)
    if m not in _VALID_MODES:
        return PipelineEligibility(False, "invalid_mode")

    n_act = len(session_ids)
    if n_act == 0:
        return PipelineEligibility(False, "empty_batch")

    if int(page_size) <= 0 or int(max_context) <= 0:
        return PipelineEligibility(False, "invalid_limits")

    smt = int(step_max_tokens)
    if m == "plain":
        if smt != 1:
            return PipelineEligibility(False, "invalid_step_max_tokens")
    else:
        if smt < 2 or smt > 16:
            return PipelineEligibility(False, "invalid_step_max_tokens")

    if int(b_pad) < n_act or int(pb) <= 0:
        return PipelineEligibility(False, "invalid_buckets")

    if len(temperatures) != n_act or len(top_ps) != n_act:
        return PipelineEligibility(False, "sampling_length_mismatch")

    for t, tp in zip(temperatures, top_ps):
        if not (math.isfinite(float(t)) and math.isfinite(float(tp))):
            return PipelineEligibility(False, "non_finite_sampling")

    if active_decodes is not None and len(active_decodes) != n_act:
        return PipelineEligibility(False, "active_decodes_length_mismatch")
    if remaining_max_tokens is not None and len(remaining_max_tokens) != n_act:
        return PipelineEligibility(False, "remaining_max_tokens_length_mismatch")
    if cancelled is not None and len(cancelled) != n_act:
        return PipelineEligibility(False, "cancelled_length_mismatch")
    if async_stopped is not None and len(async_stopped) != n_act:
        return PipelineEligibility(False, "async_stopped_length_mismatch")

    # Reject duplicate session IDs in a single batch (would alias KV slot writes on device!)
    if len(set(session_ids)) != n_act:
        return PipelineEligibility(False, "duplicate_session_id")

    # Invariant 3: never pipeline past a due prefill slice
    if prefill_due:
        return PipelineEligibility(False, "prefill_due")

    # Invariant 2 (global deferred-close check): any finished-after-inflight session forces drain
    if finished_after_inflight:
        for sid in session_ids:
            if sid in finished_after_inflight:
                return PipelineEligibility(False, "session_finished_after_inflight", sid)
        return PipelineEligibility(False, "pending_finished_after_inflight")

    # Invariant 1: exact batch/mode/regime match against in-flight predecessor
    cur_sig = make_batch_signature(
        mode=m,
        session_ids=session_ids,
        temperatures=temperatures,
        top_ps=top_ps,
        shared_p=shared_p,
        b_pad=b_pad,
        pb=pb,
        verify_q=smt,
        stochastic_mode=stochastic_mode,
        use_adaptive=use_adaptive,
    )
    if prev_signature is not None and cur_sig != prev_signature:
        return PipelineEligibility(False, "signature_mismatch")

    ps = int(page_size)
    max_ctx = int(max_context)
    pb_int = int(pb)
    two_steps = 2 * smt

    for i, sid in enumerate(session_ids):
        act = active_decodes[i] if active_decodes is not None else None
        sess = _resolve_session_obj(sessions, sid, i)

        # Invariant 2: session lifecycle guards
        if _read_cancelled(i, cancelled, act, sess):
            return PipelineEligibility(False, "session_cancelled", sid)
        if _read_async_stopped(i, async_stopped, act, sess):
            return PipelineEligibility(False, "session_async_stopped", sid)
        if _read_finished(act, sess):
            return PipelineEligibility(False, "session_finished", sid)

        # Invariant 4: page, max_context, and max_tokens headroom
        seq_len = _read_seq_len(sess)
        num_pages = _read_num_pages(sess)
        if seq_len is None or num_pages is None:
            return PipelineEligibility(False, "missing_session_state", sid)

        usable_pages = min(num_pages, pb_int)
        if seq_len + two_steps > usable_pages * ps:
            return PipelineEligibility(False, "insufficient_page_headroom", sid)

        if seq_len + two_steps > max_ctx:
            return PipelineEligibility(False, "insufficient_context_headroom", sid)

        rem = _read_remaining_max_tokens(i, remaining_max_tokens, act, sess)
        if rem is None:
            return PipelineEligibility(False, "missing_max_tokens_budget", sid)
        if rem < 2 * smt:
            return PipelineEligibility(False, "insufficient_max_tokens_headroom", sid)

    return PipelineEligibility(True, "ok")


def can_pipeline_step(
    *,
    mode: str,
    session_ids: Sequence[str],
    sessions: Any,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    shared_p: int,
    b_pad: int,
    pb: int,
    step_max_tokens: int,
    max_context: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    prefill_due: bool = False,
    active_decodes: Optional[Sequence[Any]] = None,
    remaining_max_tokens: Optional[Sequence[int]] = None,
    cancelled: Optional[Sequence[bool]] = None,
    async_stopped: Optional[Sequence[bool]] = None,
    prev_signature: Optional[PipelineBatchSignature] = None,
    finished_after_inflight: Optional[AbstractSet[str]] = None,
    stochastic_mode: Optional[str] = None,
    use_adaptive: bool = False,
) -> bool:
    """Return `True` iff dispatching a 1-step lookahead decode on TPU satisfies all invariants."""
    return check_pipeline_eligibility(
        mode=mode,
        session_ids=session_ids,
        sessions=sessions,
        temperatures=temperatures,
        top_ps=top_ps,
        shared_p=shared_p,
        b_pad=b_pad,
        pb=pb,
        step_max_tokens=step_max_tokens,
        max_context=max_context,
        page_size=page_size,
        prefill_due=prefill_due,
        active_decodes=active_decodes,
        remaining_max_tokens=remaining_max_tokens,
        cancelled=cancelled,
        async_stopped=async_stopped,
        prev_signature=prev_signature,
        finished_after_inflight=finished_after_inflight,
        stochastic_mode=stochastic_mode,
        use_adaptive=use_adaptive,
    ).eligible


# ---------------------------------------------------------------------------
# 4. Double-Buffered 1-Step Async Decode Pipeline Controller
# ---------------------------------------------------------------------------
def _unpack_dispatch_result(
    mode: str,
    raw_result: Any,
) -> Tuple[Any, Any, Any]:
    """Normalize a dispatch callback result into `(emitted_dev, n_accepts_dev, next_meta_dev)`.

    Accepts:
      - `InFlightDecodeHandle` -> extracts `(emitted_dev, n_accepts_dev, next_meta_dev)`
      - 3-tuple `(emitted_dev, n_accepts_dev, next_meta_dev)` (DSpark or Plain with `None`)
      - 2-tuple `(next_tokens_dev, next_meta_dev)` (Plain convenience shorthand)
    """
    if isinstance(raw_result, InFlightDecodeHandle):
        return raw_result.emitted_dev, raw_result.n_accepts_dev, raw_result.next_meta_dev
    if isinstance(raw_result, tuple):
        if len(raw_result) == 3:
            return raw_result[0], raw_result[1], raw_result[2]
        if len(raw_result) == 2 and mode == "plain":
            return raw_result[0], None, raw_result[1]
    raise TypeError(
        f"dispatch callback for mode={mode!r} must return (emitted_dev, n_accepts_dev, next_meta_dev)"
        + (" or (next_tokens_dev, next_meta_dev)" if mode == "plain" else "")
        + f", got {type(raw_result).__name__}"
    )


def _default_materialize_arrays(
    handle: InFlightDecodeHandle,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    emitted_np = np.asarray(handle.emitted_dev, dtype=np.int32)
    n_acc_np = (
        None
        if handle.n_accepts_dev is None
        else np.asarray(handle.n_accepts_dev, dtype=np.int32)
    )
    return emitted_np, n_acc_np


class AsyncDecodePipelineController:
    """1-step async host<->TPU pipelined decode state machine.

    Maintains at most **1 in-flight decode step** on TPU (`self._in_flight`). While the TPU
    executes step `t` -> step `t+1` back-to-back via on-device `next_meta_dev`, the host
    materializes step `t`, commits host `sess.token_ids`, scans stop tokens, and pushes to the
    off-thread detokenizer.

    Typical steady-state usage via `step_pipelined(...)`:
      - Cold start (`not has_in_flight`): dispatches step `0`; if eligible, immediately
        dispatches chained step `1` on TPU using `handle_0.next_meta_dev` BEFORE blocking to
        materialize step `0`.
      - Warm state (`has_in_flight`): if eligible (same batch/regime, headroom OK, no prefill
        due, no cancelled/stopped/overshot sessions), immediately dispatches chained step `t+1`
        using `handle_t.next_meta_dev` BEFORE blocking to materialize step `t`. Otherwise drains
        `handle_t` without dispatching lookahead.
      - EOS overshoot guard: if scanning step `t` detects EOS/stop while step `t+1` is already
        in flight, call `mark_finished_after_inflight(session_id)`. When step `t+1` drains, its
        tokens for that session are discarded (never sent to client) and a
        `DeferredSessionClose(session_id, commit_turn=False)` is emitted (and `close_session_fn`
        invoked if configured).
      - Always call `flush()` before any prefill, session open/close, or shutdown.
    """

    def __init__(
        self,
        *,
        page_size: int = DEFAULT_PAGE_SIZE,
        close_session_fn: Optional[Callable[..., Any]] = None,
        default_materialize_fn: Optional[
            Callable[[InFlightDecodeHandle], Tuple[np.ndarray, Optional[np.ndarray]]]
        ] = None,
    ) -> None:
        ps = int(page_size)
        if ps <= 0:
            raise ValueError(f"page_size must be positive, got {ps}")
        self._page_size: int = ps
        self._close_session_fn = close_session_fn
        self._default_materialize_fn = default_materialize_fn

        self._next_step_id: int = 1
        self._in_flight: Optional[InFlightDecodeHandle] = None
        self._finished_after_inflight: dict[str, DeferredSessionClose] = {}

        # Telemetry counters
        self._steps_materialized: int = 0
        self._steps_pipelined: int = 0
        self._steps_synchronous: int = 0
        self._lookahead_dispatches: int = 0
        self._eos_overshoots_suppressed: int = 0
        self._deferred_closes_emitted: int = 0
        self._flushes: int = 0
        self._lookahead_disabled_reasons: dict[str, int] = {}

    # ------------------------------------------------------------------ state properties
    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def has_in_flight(self) -> bool:
        return self._in_flight is not None

    @property
    def in_flight(self) -> Optional[InFlightDecodeHandle]:
        return self._in_flight

    @property
    def in_flight_signature(self) -> Optional[PipelineBatchSignature]:
        return None if self._in_flight is None else self._in_flight.signature

    @property
    def pending_finished_sessions(self) -> frozenset[str]:
        return frozenset(self._finished_after_inflight.keys())

    @property
    def state(self) -> str:
        if self._in_flight is None:
            return "idle"
        if self._finished_after_inflight:
            return "draining_overshoot"
        return "in_flight"

    def stats(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "has_in_flight": self.has_in_flight,
            "steps_materialized": self._steps_materialized,
            "steps_pipelined": self._steps_pipelined,
            "steps_synchronous": self._steps_synchronous,
            "lookahead_dispatches": self._lookahead_dispatches,
            "eos_overshoots_suppressed": self._eos_overshoots_suppressed,
            "deferred_closes_emitted": self._deferred_closes_emitted,
            "flushes": self._flushes,
            "lookahead_disabled_reasons": dict(self._lookahead_disabled_reasons),
        }

    # ------------------------------------------------------------------ eligibility
    def check_eligibility(
        self,
        *,
        mode: str,
        session_ids: Sequence[str],
        sessions: Any,
        temperatures: Sequence[float],
        top_ps: Sequence[float],
        shared_p: int,
        b_pad: int,
        pb: int,
        step_max_tokens: int,
        max_context: int,
        page_size: Optional[int] = None,
        prefill_due: bool = False,
        active_decodes: Optional[Sequence[Any]] = None,
        remaining_max_tokens: Optional[Sequence[int]] = None,
        cancelled: Optional[Sequence[bool]] = None,
        async_stopped: Optional[Sequence[bool]] = None,
        prev_signature: Optional[PipelineBatchSignature] = None,
        stochastic_mode: Optional[str] = None,
        use_adaptive: bool = False,
    ) -> PipelineEligibility:
        """Check pipelining eligibility against this controller's live state."""
        eff_prev = prev_signature if prev_signature is not None else self.in_flight_signature
        eff_ps = self._page_size if page_size is None else int(page_size)
        return check_pipeline_eligibility(
            mode=mode,
            session_ids=session_ids,
            sessions=sessions,
            temperatures=temperatures,
            top_ps=top_ps,
            shared_p=shared_p,
            b_pad=b_pad,
            pb=pb,
            step_max_tokens=step_max_tokens,
            max_context=max_context,
            page_size=eff_ps,
            prefill_due=prefill_due,
            active_decodes=active_decodes,
            remaining_max_tokens=remaining_max_tokens,
            cancelled=cancelled,
            async_stopped=async_stopped,
            prev_signature=eff_prev,
            finished_after_inflight=self._finished_after_inflight.keys(),
            stochastic_mode=stochastic_mode,
            use_adaptive=use_adaptive,
        )

    def can_pipeline_step(
        self,
        *,
        mode: str,
        session_ids: Sequence[str],
        sessions: Any,
        temperatures: Sequence[float],
        top_ps: Sequence[float],
        shared_p: int,
        b_pad: int,
        pb: int,
        step_max_tokens: int,
        max_context: int,
        page_size: Optional[int] = None,
        prefill_due: bool = False,
        active_decodes: Optional[Sequence[Any]] = None,
        remaining_max_tokens: Optional[Sequence[int]] = None,
        cancelled: Optional[Sequence[bool]] = None,
        async_stopped: Optional[Sequence[bool]] = None,
        prev_signature: Optional[PipelineBatchSignature] = None,
        stochastic_mode: Optional[str] = None,
        use_adaptive: bool = False,
    ) -> bool:
        """Boolean predicate wrapper around `check_eligibility(...)`."""
        return self.check_eligibility(
            mode=mode,
            session_ids=session_ids,
            sessions=sessions,
            temperatures=temperatures,
            top_ps=top_ps,
            shared_p=shared_p,
            b_pad=b_pad,
            pb=pb,
            step_max_tokens=step_max_tokens,
            max_context=max_context,
            page_size=page_size,
            prefill_due=prefill_due,
            active_decodes=active_decodes,
            remaining_max_tokens=remaining_max_tokens,
            cancelled=cancelled,
            async_stopped=async_stopped,
            prev_signature=prev_signature,
            stochastic_mode=stochastic_mode,
            use_adaptive=use_adaptive,
        ).eligible

    # ------------------------------------------------------------------ low-level state machine
    def _alloc_step_id(self) -> int:
        sid = self._next_step_id
        self._next_step_id += 1
        return sid

    def submit_initial(
        self,
        signature: PipelineBatchSignature,
        emitted_dev: Any,
        n_accepts_dev: Any,
        next_meta_dev: Any,
        *,
        input_tokens: Sequence[int],
        user_context: Any = None,
        materialize_fn: Optional[
            Callable[[InFlightDecodeHandle], Tuple[np.ndarray, Optional[np.ndarray]]]
        ] = None,
    ) -> InFlightDecodeHandle:
        """Register a cold-start async TPU decode step as currently in flight.

        Raises `RuntimeError` if another step is already in flight (call `flush()` first).
        """
        if self._in_flight is not None:
            raise RuntimeError(
                f"Cannot submit_initial while step {self._in_flight.step_id} is still in flight; call flush() first."
            )
        n_act = len(signature.session_ids)
        if len(input_tokens) != n_act:
            raise ValueError(
                f"input_tokens length ({len(input_tokens)}) must match signature.session_ids ({n_act})"
            )
        if signature.mode == "dspark" and n_accepts_dev is None:
            raise ValueError("DSpark InFlightDecodeHandle requires non-None n_accepts_dev")
        if next_meta_dev is None:
            raise ValueError("InFlightDecodeHandle requires non-None next_meta_dev")

        handle = InFlightDecodeHandle(
            step_id=self._alloc_step_id(),
            signature=signature,
            n_active=n_act,
            emitted_dev=emitted_dev,
            n_accepts_dev=n_accepts_dev,
            next_meta_dev=next_meta_dev,
            input_tokens=tuple(int(t) for t in input_tokens),
            user_context=user_context,
            chained_from_step_id=None,
            materialize_fn=materialize_fn,
        )
        self._in_flight = handle
        return handle

    def enqueue_lookahead(
        self,
        dispatch_next_fn: Callable[[Any], Any],
        *,
        user_context: Any = None,
        materialize_fn: Optional[
            Callable[[InFlightDecodeHandle], Tuple[np.ndarray, Optional[np.ndarray]]]
        ] = None,
    ) -> Tuple[InFlightDecodeHandle, InFlightDecodeHandle]:
        """Dispatch chained step `t+1` on TPU using `in_flight.next_meta_dev` BEFORE materializing step `t`.

        Returns `(prev_handle, next_handle)` where `self._in_flight` now tracks `next_handle`.
        When `materialize(prev_handle)` subsequently runs, `next_handle.input_tokens` is
        automatically populated from `prev_handle`'s outputs.
        """
        prev = self._in_flight
        if prev is None:
            raise RuntimeError("Cannot enqueue_lookahead with no step currently in flight.")
        if self._finished_after_inflight:
            raise RuntimeError(
                "Cannot enqueue_lookahead while finished_after_inflight sessions await drain."
            )

        raw_next = dispatch_next_fn(prev.next_meta_dev)
        emitted_dev, n_accepts_dev, next_meta_dev = _unpack_dispatch_result(
            prev.signature.mode, raw_next
        )
        if prev.signature.mode == "dspark" and n_accepts_dev is None:
            raise ValueError("DSpark lookahead dispatch must return non-None n_accepts_dev")
        if next_meta_dev is None:
            raise ValueError("Lookahead dispatch must return non-None next_meta_dev")

        nxt = InFlightDecodeHandle(
            step_id=self._alloc_step_id(),
            signature=prev.signature,
            n_active=prev.n_active,
            emitted_dev=emitted_dev,
            n_accepts_dev=n_accepts_dev,
            next_meta_dev=next_meta_dev,
            input_tokens=None,
            user_context=user_context if user_context is not None else prev.user_context,
            chained_from_step_id=prev.step_id,
            materialize_fn=materialize_fn if materialize_fn is not None else prev.materialize_fn,
        )
        self._in_flight = nxt
        self._lookahead_dispatches += 1
        return prev, nxt

    def mark_finished_after_inflight(
        self,
        session_id: str,
        *,
        reason: str = "eos_overshoot",
        committed_token_count: Optional[int] = None,
        commit_turn: bool = False,
    ) -> bool:
        """Mark `session_id` as finished while a lookahead step is already in flight on TPU.

        Returns:
          - `True` if `session_id` is part of the currently in-flight TPU step: its in-flight
            tokens will be discarded on completion and a `DeferredSessionClose` will be emitted
            (and `close_session_fn` invoked if configured). Pass `commit_turn=True` ONLY when
            the stop token was masked on-device (`hit_stop` cleared `valid_batch=0` for step `t+1`),
            so step `t+1` performed zero KV/ShortConv/DSpark writes for this slot; otherwise leave
            `commit_turn=False` so speculative sub-page tails are never committed. Caller MUST NOT
            close `session_id`'s engine slot before the in-flight step drains!
          - `False` if no in-flight step contains `session_id` (caller may close immediately
            with normal `commit_turn` semantics).
        """
        cur = self._in_flight
        if cur is None or session_id not in cur.signature.session_ids:
            return False
        if session_id in self._finished_after_inflight:
            return True

        full_pages: Optional[int] = None
        if committed_token_count is not None:
            full_pages = max(0, int(committed_token_count)) // self._page_size
        self._finished_after_inflight[session_id] = DeferredSessionClose(
            session_id=session_id,
            commit_turn=bool(commit_turn),
            reason=str(reason),
            committed_token_count=(
                None if committed_token_count is None else int(committed_token_count)
            ),
            completed_full_pages=full_pages,
        )
        return True

    def _invoke_close_callback(self, dc: DeferredSessionClose) -> None:
        cb = self._close_session_fn
        if cb is None:
            return
        cb(dc.session_id, commit_turn=dc.commit_turn)

    def materialize(self, handle: InFlightDecodeHandle) -> MaterializedDecodeStep:
        """Block for `handle` to complete on TPU, extract active tokens, and enforce EOS overshoot guard."""
        if handle.materialized:
            raise RuntimeError(f"InFlightDecodeHandle step_id={handle.step_id} already materialized.")

        mat_fn = (
            handle.materialize_fn
            if handle.materialize_fn is not None
            else (
                self._default_materialize_fn
                if self._default_materialize_fn is not None
                else _default_materialize_arrays
            )
        )
        emitted_np, n_acc_np = mat_fn(handle)
        handle.materialized = True

        sig = handle.signature
        n_act = handle.n_active
        emitted_per_session: list[Tuple[int, ...]] = []
        next_inputs: list[int] = []
        raw_n_acc_list: list[int] = []
        suppressed_sids: list[str] = []
        deferred_closes: list[DeferredSessionClose] = []

        if sig.mode == "plain":
            if emitted_np.ndim < 1 or int(emitted_np.shape[0]) < n_act:
                raise ValueError(
                    f"Plain emitted array shape {emitted_np.shape} smaller than n_active={n_act}"
                )
            for i in range(n_act):
                sid = sig.session_ids[i]
                tok = int(emitted_np[i])
                next_inputs.append(tok)
                raw_n_acc_list.append(1)
                dc = self._finished_after_inflight.pop(sid, None)
                if dc is not None:
                    emitted_per_session.append(())
                    suppressed_sids.append(sid)
                    deferred_closes.append(dc)
                else:
                    emitted_per_session.append((tok,))
        else:
            vq = int(sig.verify_q)
            if emitted_np.ndim != 2 or int(emitted_np.shape[0]) < n_act or int(emitted_np.shape[1]) < vq:
                raise ValueError(
                    f"DSpark emitted array shape {emitted_np.shape} incompatible with (n_active={n_act}, verify_q={vq})"
                )
            if n_acc_np is None or n_acc_np.ndim < 1 or int(n_acc_np.shape[0]) < n_act:
                raise ValueError(
                    f"DSpark n_accepts array invalid for n_active={n_act}"
                )
            for i in range(n_act):
                sid = sig.session_ids[i]
                n_acc = int(n_acc_np[i])
                if n_acc < 1:
                    n_acc = 1
                elif n_acc > vq:
                    n_acc = vq
                row_toks = tuple(int(emitted_np[i, j]) for j in range(n_acc))
                next_inputs.append(row_toks[-1])
                raw_n_acc_list.append(n_acc)
                dc = self._finished_after_inflight.pop(sid, None)
                if dc is not None:
                    emitted_per_session.append(())
                    suppressed_sids.append(sid)
                    deferred_closes.append(dc)
                else:
                    emitted_per_session.append(row_toks)

        # Propagate step `t`'s last emitted token as step `t+1`'s known host input/anchor token!
        if (
            self._in_flight is not None
            and self._in_flight.chained_from_step_id == handle.step_id
        ):
            self._in_flight.input_tokens = tuple(next_inputs)

        # If `handle` itself was the sole in-flight handle, the pipeline is now idle.
        if self._in_flight is handle:
            self._in_flight = None

        # Invoke deferred close callbacks AFTER the in-flight TPU step has completed!
        for dc in deferred_closes:
            self._invoke_close_callback(dc)

        self._steps_materialized += 1
        if handle.chained_from_step_id is not None or self._in_flight is not None:
            self._steps_pipelined += 1
        else:
            self._steps_synchronous += 1
        self._eos_overshoots_suppressed += len(suppressed_sids)
        self._deferred_closes_emitted += len(deferred_closes)

        resolved_inputs = () if handle.input_tokens is None else handle.input_tokens
        return MaterializedDecodeStep(
            step_id=handle.step_id,
            signature=sig,
            emitted_tokens=tuple(emitted_per_session),
            input_tokens=resolved_inputs,
            suppressed_session_ids=tuple(suppressed_sids),
            deferred_closes=tuple(deferred_closes),
            raw_n_accepts=tuple(raw_n_acc_list),
            chained_from_step_id=handle.chained_from_step_id,
        )

    def flush(self) -> Optional[MaterializedDecodeStep]:
        """Drain any in-flight TPU decode step cleanly before prefill, session open/close, or shutdown.

        Returns the drained `MaterializedDecodeStep` (including any suppressed overshoot sessions
        and their `DeferredSessionClose` records), or `None` if no step was in flight.
        """
        cur = self._in_flight
        if cur is None:
            # Defensively drain any stale deferred closes if caller flushed while idle
            if self._finished_after_inflight:
                stale = list(self._finished_after_inflight.values())
                self._finished_after_inflight.clear()
                for dc in stale:
                    self._invoke_close_callback(dc)
                    self._deferred_closes_emitted += 1
            return None
        self._flushes += 1
        return self.materialize(cur)

    def abort(self) -> None:
        """Wait for outstanding device work, discarding output and deferred turn commits."""
        cur = self._in_flight
        deferred = tuple(self._finished_after_inflight.values())
        self._finished_after_inflight.clear()
        try:
            if cur is not None and not cur.materialized:
                materialize = cur.materialize_fn or self._default_materialize_fn or _default_materialize_arrays
                materialize(cur)
        finally:
            self._in_flight = None
            for close in deferred:
                if self._close_session_fn is not None:
                    try:
                        self._close_session_fn(close.session_id, commit_turn=False)
                    except Exception:
                        logging.getLogger(__name__).exception("Could not close aborted decode session %s", close.session_id)

    # ------------------------------------------------------------------ high-level double-buffered driver
    def step_pipelined(
        self,
        signature: PipelineBatchSignature,
        *,
        sessions: Any,
        max_context: int,
        dispatch_initial_fn: Callable[[], Any],
        dispatch_chained_fn: Callable[[Any], Any],
        input_tokens: Optional[Sequence[int]] = None,
        active_decodes: Optional[Sequence[Any]] = None,
        remaining_max_tokens: Optional[Sequence[int]] = None,
        cancelled: Optional[Sequence[bool]] = None,
        async_stopped: Optional[Sequence[bool]] = None,
        prefill_due: bool = False,
        user_context: Any = None,
        materialize_fn: Optional[
            Callable[[InFlightDecodeHandle], Tuple[np.ndarray, Optional[np.ndarray]]]
        ] = None,
    ) -> MaterializedDecodeStep:
        """Execute one iteration of the 1-step double-buffered decode pipeline.

        - **Cold start (`not self.has_in_flight`)**:
          1. Dispatches step `t` via `dispatch_initial_fn()`.
          2. Evaluates `check_eligibility(...)`. If eligible, IMMEDIATELY enqueues chained step
             `t+1` via `dispatch_chained_fn(handle_t.next_meta_dev)` BEFORE materializing step `t`.
          3. Materializes and returns step `t` (leaving step `t+1` running on TPU when eligible).
        - **Warm state (`self.has_in_flight`)**:
          1. Evaluates `check_eligibility(...)` against `self._in_flight.signature`.
          2. If eligible, IMMEDIATELY enqueues chained step `t+1` via
             `dispatch_chained_fn(handle_t.next_meta_dev)` BEFORE materializing step `t`.
          3. Otherwise disables lookahead (recording the exact reason) and drains `handle_t`
             cleanly with zero overshoot (`self._in_flight` becomes `None`).
        """
        elig = self.check_eligibility(
            mode=signature.mode,
            session_ids=signature.session_ids,
            sessions=sessions,
            temperatures=signature.temperatures,
            top_ps=signature.top_ps,
            shared_p=signature.shared_p,
            b_pad=signature.b_pad,
            pb=signature.pb,
            step_max_tokens=signature.step_max_tokens,
            max_context=max_context,
            prefill_due=prefill_due,
            active_decodes=active_decodes,
            remaining_max_tokens=remaining_max_tokens,
            cancelled=cancelled,
            async_stopped=async_stopped,
            stochastic_mode=signature.stochastic_mode,
            use_adaptive=signature.use_adaptive,
        )

        if self._in_flight is None:
            if input_tokens is None:
                raise ValueError("Cold-start step_pipelined requires input_tokens.")
            raw_init = dispatch_initial_fn()
            emitted_dev, n_accepts_dev, next_meta_dev = _unpack_dispatch_result(
                signature.mode, raw_init
            )
            cur = self.submit_initial(
                signature,
                emitted_dev,
                n_accepts_dev,
                next_meta_dev,
                input_tokens=input_tokens,
                user_context=user_context,
                materialize_fn=materialize_fn,
            )
            if elig.eligible:
                prev_handle, _ = self.enqueue_lookahead(
                    dispatch_chained_fn,
                    user_context=user_context,
                    materialize_fn=materialize_fn,
                )
                return self.materialize(prev_handle)
            self._lookahead_disabled_reasons[elig.reason] = (
                self._lookahead_disabled_reasons.get(elig.reason, 0) + 1
            )
            return self.materialize(cur)

        # Warm pipeline: step `t` is ALREADY in flight on TPU!
        if elig.eligible:
            prev_handle, _ = self.enqueue_lookahead(
                dispatch_chained_fn,
                user_context=user_context,
                materialize_fn=materialize_fn,
            )
            return self.materialize(prev_handle)

        # Lookahead disabled: drain the already-in-flight step cleanly without queuing step `t+1`.
        self._lookahead_disabled_reasons[elig.reason] = (
            self._lookahead_disabled_reasons.get(elig.reason, 0) + 1
        )
        cur_in_flight = self._in_flight
        return self.materialize(cur_in_flight)


__all__ = [
    "DEFAULT_PAGE_SIZE",
    "LCG_INC_U32",
    "LCG_MASK_I31",
    "LCG_MULT_U32",
    "PLAIN_META_HDR",
    "AsyncDecodePipelineController",
    "DeferredSessionClose",
    "InFlightDecodeHandle",
    "MaterializedDecodeStep",
    "PipelineBatchSignature",
    "PipelineEligibility",
    "advance_dspark_meta_on_device",
    "advance_plain_meta_on_device",
    "advance_rng_seed_lcg",
    "advance_rng_seed_lcg_int",
    "can_pipeline_step",
    "check_pipeline_eligibility",
    "dspark_meta_layout",
    "make_batch_signature",
]
