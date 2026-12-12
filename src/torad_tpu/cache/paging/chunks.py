# cython: annotation_typing=False
"""Plan page-aligned chunks and build padded host batches."""

from __future__ import annotations

from bisect import bisect_left
from typing import TYPE_CHECKING, NamedTuple, Sequence

from torad_tpu.kernels.quantization.kv_layout import BLOCKSPEC_PAGE_SIZE

if TYPE_CHECKING:
    import numpy as np


PADDED_PREFILL_BUCKETS: tuple[int, ...] = (16, 64, 256, 512, 1024, 2048)


DEFAULT_PAGE_SIZE = BLOCKSPEC_PAGE_SIZE


class PaddedPrefillBatch(NamedTuple):
    """Host-prepared batch inputs for one padded chunked-prefill forward pass (`B = 1`)."""

    tok_ids: np.ndarray         # (1, padded_chunk) int32
    q_positions: np.ndarray     # (1, padded_chunk) int32 (monotonic `pos + j` -> causal mask excludes `j >= n_valid`)
    valid_tok_mask: np.ndarray  # (1, padded_chunk) bool  (`True` iff `j < n_valid`)
    n_valid_arr: np.ndarray     # (1,) int32              (`n_valid`)
    seq_lens: np.ndarray        # (1,) int32              (`pos + n_valid`)
    write_phys: np.ndarray      # (1, padded_chunk) int32
    write_offs: np.ndarray      # (1, padded_chunk) int32


def plan_next_prefill_chunk(
    pos: int,
    total: int,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    buckets: tuple[int, ...] = PADDED_PREFILL_BUCKETS,
    align_to_page_boundary: bool = True,
) -> tuple[int, int]:
    """Choose `(n_valid, padded_chunk)` for the next chunked-prefill step.

    Guarantees:
      - `1 <= n_valid <= padded_chunk` and `padded_chunk in buckets`.
      - Any remaining tail `rem <= max(buckets)` with no intervening `page_size` boundary
        completes in **one single padded pass** (e.g. `511 -> (511, 512)`, `45 -> (45, 64)`,
        `1023 -> (1023, 1024)`).
      - When `align_to_page_boundary=True`:
          * Unaligned `pos % page_size != 0` snaps onto `next_boundary = ((pos // page_size) + 1) * page_size`
            whenever `next_boundary <= total` so `V3PagePrefixCache` receives exact `1024`-token boundaries.
          * Aligned `pos % page_size == 0` with `rem >= page_size` advances an exact multiple of
            `page_size` (`2048` = 2 full pages when `rem >= 2048`, or `1024` = 1 full page when
            `1024 <= rem < 2048`), never straddling a `1024`-page boundary with a partial tail.
    """
    if pos < 0:
        raise ValueError(f"pos must be >= 0, got {pos}")
    if total <= pos:
        raise ValueError(f"Expected pos < total, got pos={pos}, total={total}")
    if page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    if not buckets:
        raise ValueError("buckets must be non-empty")

    sorted_buckets = tuple(sorted(int(b) for b in buckets))
    if sorted_buckets[0] < 1:
        raise ValueError(f"All prefill buckets must be >= 1, got {buckets}")
    max_bucket = sorted_buckets[-1]
    rem = total - pos

    if not align_to_page_boundary:
        n_valid = min(rem, max_bucket)
    else:
        # `V3PagePrefixCache` snapshots the final full-page boundary strictly before `total`
        # (`last_full_end = ((total - 1) // page_size) * page_size`), so never jump past it.
        last_full_end = ((total - 1) // page_size) * page_size
        if pos % page_size != 0:
            next_boundary = ((pos // page_size) + 1) * page_size
            if next_boundary <= total:
                n_valid = min(rem, next_boundary - pos, max_bucket)
            else:
                n_valid = min(rem, max_bucket)
        elif rem < page_size:
            # Final partial page tail (`1 <= rem < page_size`): finishes in ONE padded pass!
            n_valid = min(rem, max_bucket)
        else:
            # `pos` sits on an exact `k * page_size` boundary with `rem >= page_size`.
            max_full_pages = max_bucket // page_size
            if max_full_pages >= 1:
                n_pages = min(rem // page_size, max_full_pages)
                n_valid = n_pages * page_size
            else:
                n_valid = min(rem, page_size, max_bucket)

        if pos < last_full_end < pos + n_valid:
            n_valid = last_full_end - pos

    idx = bisect_left(sorted_buckets, n_valid)
    padded_chunk = sorted_buckets[idx]
    return n_valid, padded_chunk


def plan_all_prefill_chunks(
    pos: int,
    total: int,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    buckets: tuple[int, ...] = PADDED_PREFILL_BUCKETS,
    align_to_page_boundary: bool = True,
) -> list[tuple[int, int]]:
    """Return the full `[(n_valid, padded_chunk), ...]` schedule from `pos` to `total`."""
    if pos == total:
        return []
    steps: list[tuple[int, int]] = []
    cur = pos
    while cur < total:
        nv, pc = plan_next_prefill_chunk(
            cur,
            total,
            page_size=page_size,
            buckets=buckets,
            align_to_page_boundary=align_to_page_boundary,
        )
        steps.append((nv, pc))
        cur += nv
    return steps


def build_padded_prefill_batch(
    prompt_tokens: Sequence[int] | np.ndarray,
    pos: int,
    n_valid: int,
    padded_chunk: int,
    page_table: Sequence[int] | np.ndarray,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> PaddedPrefillBatch:
    """Build `(1, padded_chunk)` prefill arrays with monotonic `q_positions` and masked tail slots.

    Mathematical causal invariant:
      `q_positions[0, j] = pos + j` for ALL `0 <= j < padded_chunk` (both valid and padded slots).
      1. In both `swa_ring_attention_v3` and `chunked_prefill_attention_v3`, every real query
         `i < n_valid` and every padded key `j >= n_valid` satisfies
         `dist = q_pos[i] - q_pos[j] = i - j < 0`, so causal masking `dist >= 0` **automatically
         excludes every padded key** (`logit = -1e30, prob = 0.0`).
      2. `_compute_rel_bias_fast` requires `q_positions[:, 8*g + q] == q_positions[:, 8*g] + q`
         within every 8-token query group; monotonic `pos + j` preserves this invariant across the
         `n_valid` boundary even when `n_valid % 8 != 0`.
      3. `q_positions[0, 0] == pos` and `min(q_positions) == pos` preserve exact `start_pos` /
         `q_pos_min` bounds for prior-page / prior-ring history reads.
    """
    import numpy as np

    if n_valid < 1 or n_valid > padded_chunk:
        raise ValueError(
            f"Expected 1 <= n_valid <= padded_chunk, got n_valid={n_valid}, padded_chunk={padded_chunk}"
        )
    if page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    total_avail = len(prompt_tokens)
    if pos < 0 or pos + n_valid > total_avail:
        raise ValueError(
            f"Slice [{pos}:{pos + n_valid}] out of bounds for prompt_tokens of length {total_avail}"
        )

    min_pages = (pos + n_valid + page_size - 1) // page_size
    if len(page_table) < min_pages:
        raise ValueError(
            f"page_table has {len(page_table)} pages, need at least {min_pages} for pos+n_valid={pos + n_valid}"
        )

    tok_ids = np.zeros((1, padded_chunk), dtype=np.int32)
    tok_ids[0, :n_valid] = np.asarray(prompt_tokens[pos : pos + n_valid], dtype=np.int32)

    iota = np.arange(padded_chunk, dtype=np.int32)
    abs_pos = pos + iota
    q_positions = abs_pos[None, :]
    valid_tok_mask = (iota < n_valid)[None, :]
    n_valid_arr = np.asarray([n_valid], dtype=np.int32)
    seq_lens = np.asarray([pos + n_valid], dtype=np.int32)

    pt_arr = np.asarray(page_table, dtype=np.int32)
    logical_pages = abs_pos // page_size
    in_pt = logical_pages < pt_arr.shape[0]
    safe_lp = np.minimum(logical_pages, pt_arr.shape[0] - 1)
    write_phys = pt_arr[safe_lp][None, :].astype(np.int32, copy=False)
    write_offs = np.where(in_pt, abs_pos % page_size, 0)[None, :].astype(np.int32, copy=False)

    return PaddedPrefillBatch(
        tok_ids=tok_ids,
        q_positions=q_positions,
        valid_tok_mask=valid_tok_mask,
        n_valid_arr=n_valid_arr,
        seq_lens=seq_lens,
        write_phys=write_phys,
        write_offs=write_offs,
    )
