# cython: annotation_typing=False
"""Speculative token verification and rejection inside the fused decode program."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from torad_tpu.kernels.collectives.wire import _resolve_axis_size as _resolve_axis_size


DSPARK_NUM_DRAFTS: int = 7


DSPARK_VERIFY_BLOCK: int = 1 + DSPARK_NUM_DRAFTS  # 8


LOG2E: float = 1.4426950408889634


NEG_INF: float = -1.0e30


def compute_dspark_draft_confidences(
    draft_logits: jax.Array,
    *,
    temps: jax.Array | float | None = None,
    axis_name: str | None = None,
    metric: str = "top1_prob",
) -> jax.Array:
    """Compute DSpark per-step draft acceptance confidences from logits `(..., V)` -> `(...) float32`.

    Crucially, confidence at step `j` reads ONLY `draft_logits[..., j, :]` (determined by context
    and `d_{0..j-1}`) and NEVER inspects the sampled token `d_j`. Conditioning verify trimming on
    `draft_logits` therefore leaves `q_j(d_j)` completely unbiased at every untrimmed step!

    Args:
        draft_logits: `(B, K, V)` or `(B, V)` unsharded or TP-vocab-sharded draft logits.
        temps:        Optional scalar or `(B,)` sampling temperatures. Greedy steps (`temps is None`
                      or `temps <= 1e-5`) evaluate calibrated logits at `T_eff = 1.0`; stochastic
                      steps evaluate temperature-scaled `draft_logits / T_eff`.
        axis_name:    Optional collective axis (e.g. `"tp"`) when `V` is sharded across TP chips.
        metric:       `"top1_prob"` (`max(softmax(logits / T_eff))`, default) or `"top2_margin"`
                      (`p_top1 - p_top2`, supported on unsharded logits).

    Returns:
        `draft_conf`: `float32` tensor of shape `draft_logits.shape[:-1]` (`(B, 7)` for 7-step DSpark)
        with values strictly in `[0.0, 1.0]`.
    """
    if draft_logits.ndim < 2:
        raise ValueError(
            f"Expected >=2D draft_logits `(..., V)`, got shape {draft_logits.shape}"
        )
    if metric not in ("top1_prob", "top2_margin"):
        raise ValueError(f"Unsupported confidence metric={metric!r}; expected 'top1_prob' or 'top2_margin'")

    logits_f32 = draft_logits.astype(jnp.float32)
    if temps is not None:
        t_arr = jnp.asarray(temps, dtype=jnp.float32)
        is_greedy = t_arr <= jnp.float32(1e-5)
        t_eff = jnp.where(is_greedy, jnp.float32(1.0), jnp.clip(t_arr, 0.05, 100.0))
        while t_eff.ndim < logits_f32.ndim:
            t_eff = t_eff[..., None]
        scaled = logits_f32 / t_eff
    else:
        scaled = logits_f32

    valid_v = jnp.isfinite(scaled) & (scaled > jnp.float32(NEG_INF * 0.5))
    masked = jnp.where(valid_v, scaled, jnp.float32(NEG_INF))
    axis_size = _resolve_axis_size(axis_name)

    m_loc = jnp.max(masked, axis=-1)
    any_loc = jnp.any(valid_v, axis=-1)
    if axis_size > 1:
        assert axis_name is not None
        m_glob = jax.lax.pmax(m_loc, axis_name=axis_name)
        any_valid = jax.lax.pmax(any_loc.astype(jnp.int32), axis_name=axis_name).astype(jnp.bool_)
    else:
        m_glob = m_loc
        any_valid = any_loc

    safe_m = jnp.where(any_valid, m_glob, jnp.float32(0.0))
    exp_loc = jnp.where(
        valid_v,
        jnp.exp2((masked - safe_m[..., None]) * jnp.float32(LOG2E)),
        jnp.float32(0.0),
    )
    z_loc = jnp.sum(exp_loc, axis=-1)
    z_glob = jax.lax.psum(z_loc, axis_name=axis_name) if axis_size > 1 else z_loc
    # Since max_v(masked - m_glob) == 0 => max_v exp_loc == 1.0, max(softmax) == 1.0 / z_glob!
    p_top1 = jnp.where(
        any_valid & (z_glob > jnp.float32(0.0)),
        jnp.float32(1.0) / jnp.maximum(z_glob, jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    if metric == "top1_prob":
        return jnp.clip(p_top1, 0.0, 1.0)

    # metric == "top2_margin": p_(1) - p_(2)
    if axis_size > 1:
        assert axis_name is not None
        k_loc = min(2, masked.shape[-1])
        top2_loc, _ = jax.lax.top_k(masked, k_loc)
        gathered_top = jax.lax.all_gather(top2_loc, axis_name=axis_name, axis=-1, tiled=True)
        top2_vals, _ = jax.lax.top_k(gathered_top, min(2, gathered_top.shape[-1]))
    else:
        top2_vals, _ = jax.lax.top_k(masked, min(2, masked.shape[-1]))

    if top2_vals.shape[-1] < 2:
        return jnp.clip(p_top1, 0.0, 1.0)

    second_val = top2_vals[..., 1]
    second_valid = second_val > jnp.float32(NEG_INF * 0.5)
    p_top2 = jnp.where(
        any_valid & second_valid & (z_glob > jnp.float32(0.0)),
        jnp.exp2((second_val - safe_m) * jnp.float32(LOG2E)) / jnp.maximum(z_glob, jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    return jnp.clip(p_top1 - p_top2, 0.0, 1.0)


def compute_draft_survival(draft_conf: jax.Array) -> jax.Array:
    """Compute running cumulative survival `jnp.cumprod(draft_conf, axis=-1)` in `[0.0, 1.0]`."""
    clean = jnp.where(
        jnp.isfinite(draft_conf),
        jnp.clip(draft_conf.astype(jnp.float32), 0.0, 1.0),
        jnp.float32(0.0),
    )
    return jnp.cumprod(clean, axis=-1)


def build_in_graph_verify_mask(
    valid_batch: jax.Array,
    draft_conf: jax.Array,
    *,
    min_survival: jax.Array | float = 0.0,
    max_drafts: jax.Array | int | None = None,
) -> jax.Array:
    """Build static-shape prefix-monotonic `valid_verify_tok: (B, K + 1) bool` (`(B, 8)` for `K = 7`).

    Invariants:
      1. `valid_verify_tok[b, 0]` (anchor/bonus slot) is ALWAYS `valid_batch[b]`.
      2. Draft slot `j + 1` (`j in 0..K-1`) is valid iff
         `valid_batch[b] & (survival[b, j] >= min_survival) & (j < max_drafts[b])` (prefix-monotonic).
    """
    if draft_conf.ndim != 2:
        raise ValueError(f"Expected 2D (B, K) draft_conf, got shape {draft_conf.shape}")
    bsz, num_drafts = draft_conf.shape
    vb = valid_batch.astype(jnp.bool_)
    if vb.shape != (bsz,):
        raise ValueError(f"Expected valid_batch shape ({bsz},), got {vb.shape}")

    survival = compute_draft_survival(draft_conf)  # (B, K) f32, monotonically non-increasing
    min_s = jnp.asarray(min_survival, dtype=jnp.float32)
    if min_s.ndim == 1 and min_s.shape == (bsz,):
        min_s = min_s[:, None]

    j_idx = jnp.arange(num_drafts, dtype=jnp.int32)[None, :]  # (1, K)
    if max_drafts is None:
        within_max = jnp.ones((bsz, num_drafts), dtype=jnp.bool_)
    else:
        md = jnp.asarray(max_drafts, dtype=jnp.int32)
        if md.ndim == 0:
            within_max = j_idx < md
        elif md.shape == (bsz,):
            within_max = j_idx < md[:, None]
        else:
            raise ValueError(f"Expected scalar or ({bsz},) max_drafts, got shape {md.shape}")

    raw_draft_valid = vb[:, None] & (survival >= min_s) & within_max
    # Enforce strict prefix monotonicity even if caller supplied per-position min_survival
    draft_valid = jnp.cumprod(raw_draft_valid.astype(jnp.int32), axis=-1).astype(jnp.bool_)
    return jnp.concatenate([vb[:, None], draft_valid], axis=-1)


def apply_trimmed_verify_rejection(
    matches: jax.Array,
    valid_verify_tok: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Force trimmed draft slots `~valid_verify_tok[:, j+1]` to `matches[:, j] = False`.

    Returns:
        `(gated_matches, n_accepts)` where:
          - `gated_matches`: `(B, K) bool` with trimmed slots unconditionally rejected.
          - `n_accepts`:     `(B,) int32` in `[1 .. K + 1]` (`1 + accepted_drafts` for valid batch
                             rows, `1` for padded rows, matching `live_tpu_v3_runner.py`), stopping
                             cleanly at or before the first trimmed slot `t_first` so neither
                             replacement sampling (`index = n_accepts - 1 < t_first`) nor KV/conv
                             scatter (`j < n_accepts <= t_first`) ever reads a trimmed slot!
    """
    if matches.ndim != 2:
        raise ValueError(f"Expected 2D (B, K) matches, got shape {matches.shape}")
    bsz, num_drafts = matches.shape
    if valid_verify_tok.shape != (bsz, num_drafts + 1):
        raise ValueError(
            f"Expected valid_verify_tok shape ({bsz}, {num_drafts + 1}), got {valid_verify_tok.shape}"
        )

    vvt = valid_verify_tok.astype(jnp.bool_)
    valid_batch = vvt[:, 0]
    gated_matches = matches.astype(jnp.bool_) & valid_batch[:, None] & vvt[:, 1:]
    prefix_ok = jnp.cumprod(gated_matches.astype(jnp.int32), axis=-1).astype(jnp.bool_)
    accepted_drafts = jnp.sum(prefix_ok.astype(jnp.int32), axis=-1)  # (B,) in [0..K]
    n_accepts = jnp.where(valid_batch, jnp.int32(1) + accepted_drafts, jnp.int32(1))
    return gated_matches, n_accepts


def is_residual_rejection_v3(
    accepted_drafts: jax.Array,
    valid_verify_tok: jax.Array,
) -> jax.Array:
    """Return `(B,) bool`: `True` iff stop at `accepted_drafts` was a genuine verified rejection.

    In stochastic Leviathan verification:
      - If `accepted_drafts < K` AND `valid_verify_tok[b, accepted_drafts + 1]` is `True`, draft
        `d_k` was tested against `p_k` and rejected -> sample replacement from `max(0, p_k - q_k)`.
      - Otherwise (`accepted_drafts == K`, OR slot `accepted_drafts + 1` was trimmed so `d_k` was
        accepted with probability 0 before verification), zero mass at position `k` was emitted via
        draft acceptance -> sample replacement/bonus token directly from `p_k`!
    """
    bsz, q_len = valid_verify_tok.shape
    num_drafts = q_len - 1
    if accepted_drafts.shape != (bsz,):
        raise ValueError(f"Expected ({bsz},) accepted_drafts, got {accepted_drafts.shape}")
    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    next_slot = jnp.minimum(accepted_drafts + jnp.int32(1), jnp.int32(num_drafts))
    slot_was_verified = valid_verify_tok.astype(jnp.bool_)[b_idx, next_slot]
    return (accepted_drafts < jnp.int32(num_drafts)) & slot_was_verified & valid_verify_tok[:, 0]


def verify_greedy_trimmed_v3(
    greedy_target_ids: jax.Array,
    draft_ids: jax.Array,
    valid_verify_tok: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lossless greedy verification with trimmed tail protection.

    Even when `greedy_target_ids[:, t_first:]` contains arbitrary garbage at trimmed slots,
    `n_accepts <= t_first` ensures `accepted_drafts = n_accepts - 1 < t_first`, so emitted tokens
    `[draft_ids[:, :accepted_drafts], greedy_target_ids[b, accepted_drafts]]` read ONLY untrimmed,
    exact target slots!

    Returns:
        `(emitted_ids, n_accepts, gated_matches)` of shapes `((B, K + 1), (B,), (B, K))`.
    """
    bsz, num_drafts = draft_ids.shape
    if greedy_target_ids.shape != (bsz, num_drafts + 1):
        raise ValueError(
            f"Expected greedy_target_ids shape ({bsz}, {num_drafts + 1}), got {greedy_target_ids.shape}"
        )
    raw_matches = greedy_target_ids[:, :num_drafts] == draft_ids
    gated_matches, n_accepts = apply_trimmed_verify_rejection(raw_matches, valid_verify_tok)
    accepted_drafts = jnp.where(valid_verify_tok[:, 0], n_accepts - jnp.int32(1), jnp.int32(0))
    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    replacement_tok = greedy_target_ids[b_idx, accepted_drafts]
    emitted = jnp.concatenate(
        [draft_ids.astype(jnp.int32), jnp.zeros((bsz, 1), dtype=jnp.int32)],
        axis=-1,
    )
    emitted = emitted.at[b_idx, accepted_drafts].set(replacement_tok.astype(jnp.int32))
    return emitted, n_accepts, gated_matches


def verify_gumbel_trimmed_v3(
    target_logits: jax.Array,
    draft_ids: jax.Array,
    q_draft_probs: jax.Array,
    q_probs: jax.Array,
    valid_verify_tok: jax.Array,
    *,
    temps: jax.Array,
    rng_key: jax.Array,
    greedy_target_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lossless Gumbel-max + Leviathan stochastic verification with trimmed tail protection.

    Uses `apply_trimmed_verify_rejection` + `is_residual_rejection_v3` so:
      1. Trimmed tail slots (`~valid_verify_tok[:, j+1]`, where MoE was skipped and `target_logits`
         at slots `>= t_first` may be arbitrary/corrupted) NEVER affect `n_accepts` or `emitted_ids`.
      2. Genuine rejections sample from `max(0, p_k - q_k)` via Gumbel-max, while stops caused by
         trimming sample directly from `p_k` via Gumbel-max — yielding exact 0-TVD target marginals!

    Returns:
        `(emitted_ids, n_accepts, gated_matches)` of shapes `((B, K + 1), (B,), (B, K))`.
    """
    bsz, num_drafts = draft_ids.shape
    vocab_size = target_logits.shape[-1]
    if target_logits.shape != (bsz, num_drafts + 1, vocab_size):
        raise ValueError(
            f"Expected target_logits shape ({bsz}, {num_drafts + 1}, {vocab_size}), got {target_logits.shape}"
        )
    if q_probs.shape != (bsz, num_drafts, vocab_size):
        raise ValueError(
            f"Expected q_probs shape ({bsz}, {num_drafts}, {vocab_size}), got {q_probs.shape}"
        )
    if q_draft_probs.shape != (bsz, num_drafts):
        raise ValueError(
            f"Expected q_draft_probs shape ({bsz}, {num_drafts}), got {q_draft_probs.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    j_idx = jnp.arange(num_drafts, dtype=jnp.int32)[None, :]
    t_arr = jnp.asarray(temps, dtype=jnp.float32)
    is_greedy = t_arr <= jnp.float32(1e-5)
    safe_t = jnp.where(is_greedy, jnp.float32(1.0), t_arr)[:, None, None]

    # Sanitize non-finite entries in trimmed target_logits slots so softmax never propagates NaN
    logits_f32 = target_logits.astype(jnp.float32)
    valid_v = jnp.isfinite(logits_f32) & (logits_f32 > jnp.float32(NEG_INF * 0.5))
    scaled = jnp.where(valid_v, logits_f32 / safe_t, jnp.float32(NEG_INF))
    any_v = jnp.any(valid_v, axis=-1, keepdims=True)
    m_max = jnp.where(any_v, jnp.max(scaled, axis=-1, keepdims=True), jnp.float32(0.0))
    exp_v = jnp.where(valid_v, jnp.exp2((scaled - m_max) * jnp.float32(LOG2E)), jnp.float32(0.0))
    p_all = exp_v / jnp.maximum(jnp.sum(exp_v, axis=-1, keepdims=True), jnp.float32(1e-12))

    if greedy_target_ids is None:
        greedy_ids = jnp.argmax(
            jnp.where(valid_v, logits_f32, jnp.float32(NEG_INF)),
            axis=-1,
        ).astype(jnp.int32)
    else:
        greedy_ids = greedy_target_ids.astype(jnp.int32)

    safe_draft = jnp.clip(draft_ids, 0, vocab_size - 1)
    p_draft = p_all[b_idx[:, None], j_idx, safe_draft]
    acc_prob = jnp.minimum(jnp.float32(1.0), p_draft / jnp.maximum(q_draft_probs.astype(jnp.float32), jnp.float32(1e-12)))

    k_acc, k_res = jax.random.split(rng_key, 2)
    u_acc = jax.random.uniform(k_acc, (bsz, num_drafts), dtype=jnp.float32)
    matches_stoch = u_acc < acc_prob
    matches_greedy = greedy_ids[:, :num_drafts] == draft_ids
    raw_matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)

    gated_matches, n_accepts = apply_trimmed_verify_rejection(raw_matches, valid_verify_tok)
    accepted_drafts = jnp.where(valid_verify_tok[:, 0], n_accepts - jnp.int32(1), jnp.int32(0))

    use_residual = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)
    p_k = p_all[b_idx, accepted_drafts, :]
    q_k = q_probs[b_idx, jnp.minimum(accepted_drafts, num_drafts - 1), :].astype(jnp.float32)
    p_res = jnp.where(use_residual[:, None], jnp.maximum(jnp.float32(0.0), p_k - q_k), p_k)
    res_mass = jnp.sum(p_res, axis=-1, keepdims=True)
    p_final = jnp.where(res_mass > jnp.float32(1e-12), p_res, p_k)

    u_res = jax.random.uniform(
        k_res,
        p_final.shape,
        dtype=jnp.float32,
        minval=1e-7,
        maxval=1.0 - 1e-7,
    )
    gumbel = -jnp.log(-jnp.log(u_res))
    scores = jnp.where(
        p_final > jnp.float32(0.0),
        jnp.log(jnp.maximum(p_final, jnp.float32(1e-30))) + gumbel,
        jnp.float32(NEG_INF),
    )
    sampled_tok = jnp.argmax(scores, axis=-1).astype(jnp.int32)
    final_tok = jnp.where(is_greedy, greedy_ids[b_idx, accepted_drafts], sampled_tok)

    emitted = jnp.concatenate(
        [draft_ids.astype(jnp.int32), jnp.zeros((bsz, 1), dtype=jnp.int32)],
        axis=-1,
    )
    emitted = emitted.at[b_idx, accepted_drafts].set(final_tok)
    return emitted, n_accepts, gated_matches
