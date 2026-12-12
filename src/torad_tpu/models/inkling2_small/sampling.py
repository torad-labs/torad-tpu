# cython: annotation_typing=False
"""Distributed full-vocab Gumbel-max and on-device nucleus sampling for the compiled decode programs.

`LIVE_NAN_TOKEN_SENTINEL` is the token a sampler emits for a row whose logits were non-finite,
so the engine can fail that session instead of streaming garbage.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.dispatch import LOG2E, NEG_INF
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp, all_gather_mixed_f32_i32_tp


LIVE_NAN_TOKEN_SENTINEL: int = -1


# ---------------------------------------------------------------------------
# Distributed Full-Vocab Gumbel-Max & On-Device Nucleus Sampling Helpers
# ---------------------------------------------------------------------------
def _sharded_softmax_and_gumbel_sample(
    logits_loc: jax.Array,
    temps: jax.Array,
    is_greedy: jax.Array,
    key: jax.Array,
    rank: jax.Array,
    v_loc: int,
    *,
    greedy_tok: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-`top_k` distributed full-vocab softmax + Gumbel-max sampling across TP chips.

    Args:
        logits_loc: `(B, V_loc)` f32 (padded vocab IDs already masked with `NEG_INF`).
        temps:      `(B,)` f32 per-row temperatures.
        is_greedy:  `(B,)` bool mask for greedy rows in mixed batches.
        key:        PRNGKey (replicated across TP).
        rank:       scalar int32 chip rank (`axis_index("tp")`).
        v_loc:      local vocab shard size (`V_loc`).
        greedy_tok: optional precomputed `(B,)` i32 greedy token to avoid recomputing argmax.

    Returns:
        `(tok: (B,) i32, prob: (B,) f32, probs_loc: (B, V_loc) f32)`
    """
    bsz = logits_loc.shape[0]
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    valid_v = logits_loc > (NEG_INF * 0.5)
    safe_t = jnp.where(is_greedy, 1.0, temps)
    scaled = jnp.where(valid_v, logits_loc / safe_t[:, None], NEG_INF)

    # 1. Distributed full-vocab softmax (2 tiny (B,) collectives: pmax + psum)
    m_loc = jnp.max(scaled, axis=-1)
    m_glob = jax.lax.pmax(m_loc, axis_name="tp")
    exp_loc = jnp.exp2((scaled - m_glob[:, None]) * LOG2E)
    exp_loc = jnp.where(valid_v, exp_loc, 0.0)
    z_glob = jnp.maximum(jax.lax.psum(jnp.sum(exp_loc, axis=-1), axis_name="tp"), 1e-12)
    probs_loc = exp_loc / z_glob[:, None]

    # 2. Exact distributed Gumbel-max sample across chips (zero top_k, zero argsort!)
    chip_key = jax.random.fold_in(key, rank)
    u = jax.random.uniform(
        chip_key, logits_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    g_score = jnp.where(valid_v, scaled + gumbel, NEG_INF)
    loc_sv = jnp.max(g_score, axis=-1)
    loc_si = jnp.argmax(g_score, axis=-1).astype(jnp.int32)
    loc_gid = rank * v_loc + loc_si
    loc_sp = probs_loc[b_1d, loc_si]

    if greedy_tok is None:
        loc_gv = jnp.max(logits_loc, axis=-1)
        loc_gi = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
        (all_sv, all_sp, all_gv), (all_gid, all_gi) = all_gather_mixed_f32_i32_tp(
            [loc_sv, loc_sp, loc_gv], [loc_gid, loc_gi], axis_name="tp", axis=-1
        )
        win_g = jnp.argmax(all_gv, axis=-1, keepdims=True)
        greedy_tok = jnp.take_along_axis(all_gi, win_g, axis=-1)[:, 0]
    else:
        (all_sv, all_sp), (all_gid,) = all_gather_mixed_f32_i32_tp(
            [loc_sv, loc_sp], [loc_gid], axis_name="tp", axis=-1
        )

    win_s = jnp.argmax(all_sv, axis=-1, keepdims=True)
    samp_tok = jnp.take_along_axis(all_gid, win_s, axis=-1)[:, 0]
    samp_prob = jnp.take_along_axis(all_sp, win_s, axis=-1)[:, 0]

    tok = jnp.where(is_greedy, greedy_tok, samp_tok)
    prob = jnp.where(is_greedy, 1.0, samp_prob)
    return tok, prob, probs_loc


def _sharded_zero_z_gumbel_argmax(
    logits_loc: jax.Array,
    temps: jax.Array,
    is_greedy: jax.Array,
    key: jax.Array | None,
    rank: jax.Array,
    v_loc: int,
    *,
    greedy_tok: jax.Array | None = None,
    gumbel_noise: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-`Z` distributed Gumbel-max sampler (`argmax_v(logits_v / T + g_v)`).

    Because `-log Z` is constant across `v`, `argmax_v(log p_v + g_v) == argmax_v(logits_v / T + g_v)`
    identically, eliminating per-step `pmax`, `exp2`, and `psum` completely (1 tiny 8-byte/row
    `all_gather` total, supporting mixed greedy + stochastic batches seamlessly).

    Returns:
        `(next_tok: (B,) i32, scaled_loc: (B, V_loc) f32)`
    """
    valid_v = logits_loc > (NEG_INF * 0.5)
    safe_t = jnp.where(is_greedy, 1.0, temps)
    scaled_loc = jnp.where(valid_v, logits_loc / safe_t[:, None], NEG_INF)

    if gumbel_noise is None:
        assert key is not None
        chip_key = jax.random.fold_in(key, rank)
        u = jax.random.uniform(
            chip_key, logits_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
        )
        gumbel_noise = -jnp.log(-jnp.log(u))

    if greedy_tok is None:
        score_loc = jnp.where(
            valid_v,
            jnp.where(is_greedy[:, None], logits_loc, scaled_loc + gumbel_noise),
            NEG_INF,
        )
    else:
        score_loc = jnp.where(valid_v, scaled_loc + gumbel_noise, NEG_INF)

    # A NaN or -Inf fails the scoring threshold too; only the explicit
    # finite padding value is exempt from the corruption check.
    loc_nonfinite = jnp.any((logits_loc != NEG_INF) & (~jnp.isfinite(logits_loc)), axis=-1)
    loc_sv = jnp.where(loc_nonfinite, jnp.float32(jnp.nan), jnp.max(score_loc, axis=-1))
    loc_gid = rank * v_loc + jnp.argmax(score_loc, axis=-1).astype(jnp.int32)
    all_sv, all_gid = all_gather_f32_i32_tp(loc_sv, loc_gid, axis_name="tp", axis=-1)
    win_s = jnp.argmax(all_sv, axis=-1, keepdims=True)
    samp_tok = jnp.take_along_axis(all_gid, win_s, axis=-1)[:, 0]
    next_tok = samp_tok if greedy_tok is None else jnp.where(is_greedy, greedy_tok, samp_tok)
    any_nonfinite = jnp.any(~jnp.isfinite(all_sv), axis=-1)
    next_tok = jnp.where(any_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), next_tok)
    return next_tok, scaled_loc


def _sample_from_gathered_topk_on_device(
    top_vals: jax.Array,
    top_ids: jax.Array,
    greedy_tok: jax.Array,
    temps: jax.Array,
    top_ps: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Exact on-device nucleus (top-p) sampling from gathered top-K candidates `(B, K)`."""
    bsz, k_total = top_vals.shape
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= 1e-5
    safe_t = jnp.where(is_greedy, 1.0, temps)[:, None]

    v_f32 = top_vals.astype(jnp.float32)
    order = jnp.argsort(-v_f32, axis=-1)
    v_s = jnp.take_along_axis(v_f32, order, axis=-1)
    ids_s = jnp.take_along_axis(top_ids, order, axis=-1)
    scaled = (v_s - v_s[:, :1]) / safe_t
    scaled = jnp.where(v_s > (NEG_INF * 0.5), scaled, -1e9)
    p_raw = jnp.exp(scaled)
    p_raw = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), 1e-12)
    cdf_excl = jnp.cumsum(p_raw, axis=-1) - p_raw
    keep = (cdf_excl < top_ps[:, None]) | (jnp.arange(k_total, dtype=jnp.int32)[None, :] == 0)
    p_nuc = jnp.where(keep, p_raw, 0.0)
    p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), 1e-12)

    u = jax.random.uniform(key, (bsz, 1), dtype=jnp.float32)
    cdf = jnp.cumsum(p_nuc, axis=-1)
    last_nz = jnp.max(
        jnp.where(p_nuc > 0.0, jnp.arange(k_total, dtype=jnp.int32)[None, :], jnp.int32(0)),
        axis=-1,
    )
    pick = jnp.minimum(jnp.sum((cdf <= u).astype(jnp.int32), axis=-1), last_nz)
    sampled = ids_s[b_1d, pick]
    row_nonfinite = (greedy_tok < 0) | jnp.any(~jnp.isfinite(top_vals), axis=-1)
    out_tok = jnp.where(is_greedy, greedy_tok, sampled)
    return jnp.where(row_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), out_tok)
