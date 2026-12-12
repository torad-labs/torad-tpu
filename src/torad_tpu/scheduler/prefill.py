# cython: annotation_typing=False
"""Classify cold work and account for outstanding prefill page demand."""

from __future__ import annotations

from typing import Iterable
from torad_tpu.scheduler.requests import _PrefillJob
from torad_tpu.engine.interface import Engine
from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
from torad_tpu.scheduler.interleave import (
    DEFAULT_FAST_COLD_TOKENS_THRESHOLD,
    DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
)


def remaining_prefill_tokens(engine: Engine, job: _PrefillJob) -> int:
    sess = getattr(engine, "sessions", {}).get(job.session_id)
    if sess is not None and getattr(sess, "prefill_tokens", None):
        return max(0, len(sess.prefill_tokens) - int(getattr(sess, "prefill_pos", 0)))
    return len(job.req.prompt_tokens)


def is_heavy_prefill_job(engine: Engine, job: _PrefillJob, warm_thresh: int) -> bool:
    """Keep a heavy prefill counted until it finishes so #2 waits for #1's prefix cache commit."""
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return init_cold > warm_thresh or remaining_prefill_tokens(engine, job) > warm_thresh


def is_fast_cold_prefill_job(engine: Engine, job: _PrefillJob, warm_thresh: int) -> bool:
    if not is_heavy_prefill_job(engine, job, warm_thresh):
        return False
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return init_cold <= DEFAULT_FAST_COLD_TOKENS_THRESHOLD


def is_deep_cold_prefill_job(engine: Engine, job: _PrefillJob) -> bool:
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return (
        init_cold > DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
        or remaining_prefill_tokens(engine, job) > DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
    )


def inflight_prefill_pages(engine: Engine, jobs: Iterable[_PrefillJob]) -> int:
    if not jobs:
        return 0
    sessions_map = getattr(engine, "sessions", None)
    ps = BLOCKSPEC_PAGE_SIZE
    total_rem = 0
    for job in jobs:
        sess = sessions_map.get(job.session_id) if isinstance(sessions_map, dict) else None
        if sess is not None and getattr(sess, "page_table", None) is not None:
            ptoks = getattr(sess, "prefill_tokens", None) or job.req.prompt_tokens
            need_p = (len(ptoks) + ps - 1) // ps if ptoks else 0
            alloc_p = len(sess.page_table)
            total_rem += max(0, need_p - alloc_p)
        else:
            rem_t = remaining_prefill_tokens(engine, job)
            total_rem += (rem_t + ps - 1) // ps if rem_t > 0 else 0
    return total_rem
