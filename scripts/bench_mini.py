"""Greedy Mini replay. Exclude model loading, tokenization and empty-cache allocation."""

import hashlib
from functools import partial
from time import perf_counter

import numpy as np

from tools.prepare_claude_code_replay_inputs import TIERS as _CAPTURE_TIERS

MIN_CONTEXT = min(_CAPTURE_TIERS)


def ids_digest(ids):
    return hashlib.sha256(np.asarray(ids, "<i4").tobytes()).hexdigest()


def shared_prefix(cold, followup, *, targets=0):
    """Keep the input predicting the first held-out token outside the snapshot."""
    context = min(len(cold), len(followup)) - targets
    if context < MIN_CONTEXT:
        raise ValueError(f"Need at least {MIN_CONTEXT:,} context tokens before the first prediction, got {context}")
    limit = context - 1 if targets else context
    shared = next((i for i in range(limit) if cold[i] != followup[i]), limit)
    if not shared or (len(followup) <= len(cold) and np.array_equal(cold[:len(followup)], followup)):
        raise ValueError("Expected a distinct followup sharing history with cold")
    return shared


def _turn(model, ids, budget, stop_ids, snapshot, logits, start, reused):
    import jax
    import jax.numpy as jnp

    cache = snapshot
    if cache.position < len(ids):
        logits, cache = model.prefill(ids[cache.position:], cache)

    ready = []
    for step in range(budget):
        if step == 0 or not hasattr(model, "decode_greedy"):
            token = int(jnp.argmax(logits))
            jax.block_until_ready(cache if not hasattr(model, "engine") else model.engine.kv)
            ready.append(perf_counter())
            if token in stop_ids or step + 1 == budget:
                break
            if hasattr(model, "decode_greedy"):
                token, cache = model.decode_greedy(token, cache)
            else:
                logits, cache = model.prefill([token], cache)
        else:
            jax.block_until_ready(model.engine.kv)
            ready.append(perf_counter())
            if token in stop_ids or step + 1 == budget:
                break
            token, cache = model.decode_greedy(token, cache)

    ttft = (ready[0] - start) * 1000
    decode = (ready[-1] - ready[0]) * 1000
    intervals = np.diff(ready) * 1000
    added = len(ids) - reused
    stats = model.device.memory_stats() or {}
    return {
        "ids_sha256": ids_digest(ids),
        "reused_tokens": reused, "input_tokens": added, "context_tokens": len(ids),
        "output_budget": budget, "output_tokens": len(ready),
        "stop_reason": "eos" if token in stop_ids else "max_tokens",
        "ttft_ms": ttft, "prefill_tokens_per_s": 1000 * added / ttft if ttft else None,
        "decode_steps": len(intervals), "decode_ms": decode,
        "decode_tokens_per_s": 1000 * len(intervals) / decode if decode else None,
        "decode_p50_ms": float(np.percentile(intervals, 50)) if len(intervals) else None,
        "decode_p95_ms": float(np.percentile(intervals, 95)) if len(intervals) else None,
        "wall_ms": ttft + decode, "device_peak_bytes_in_use": stats.get("peak_bytes_in_use"),
    }


def time_pair(model, cold, followup, budgets, stop_ids, shared, *, on_cold=None):
    """Return the timed branches and their immutable, ungenerated prefix."""
    import jax

    if min(budgets) < 1:
        raise ValueError("Output budgets must be positive")
    capacity = max(len(cold) + budgets[0], len(followup) + budgets[1]) - 1
    jax.block_until_ready(model._layers)
    empty = jax.block_until_ready(model.init_cache(capacity))
    fork = getattr(model, "fork_cache", lambda c: c)
    free = getattr(model, "free_cache", lambda c: None)
    start = perf_counter()
    logits, snapshot = model.prefill(cold[:shared], empty)
    cold_branch = fork(snapshot)
    try:
        fresh = _turn(model, cold, budgets[0], stop_ids, cold_branch, logits, start, 0)
    finally:
        if cold_branch is not snapshot:
            free(cold_branch)
    sample = {"cold": fresh, "cache_capacity": capacity}
    # Persist cold after its last synchronization, before starting the follow-up clock.
    if on_cold is not None:
        on_cold(sample)
    followup_branch = fork(snapshot)
    try:
        cached = _turn(model, followup, budgets[1], stop_ids, followup_branch, logits, perf_counter(), shared)
    finally:
        if followup_branch is not snapshot:
            free(followup_branch)
    return {**sample, "followup": cached}, snapshot


def benchmark(model, cold, followup, budgets, *, stop_ids, warm=False, on_cold=None):
    """Never include generated IDs in the next request's replay."""
    shared = shared_prefix(cold, followup)
    for label in (("first", "warm") if warm else ("first",)):
        publish = partial(on_cold, label) if on_cold is not None else None
        sample, snapshot = time_pair(model, cold, followup, budgets, stop_ids, shared, on_cold=publish)
        if hasattr(model, "free_cache"):
            model.free_cache(snapshot)
        del snapshot
        yield label, sample
