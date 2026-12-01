"""Offline first-token distribution replay and quantized-KV logit gates.

The exact identity is in real arithmetic: q(x) min(1, p(x)/q(x)) accounts for
min(p, q) of each token's mass; rejection contributes the rest, (p - q)+.
The Monte Carlo checks exercise implementations, not prove their arithmetic.
Use post-policy distributions for p and q (e.g. after nucleus truncation).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt
from operator import index
from typing import Sequence

import numpy as np

from models.inkling2_small.serving.prompt_lookup_drafter import (
    TreeVerifyTopologyV3,
    leviathan_point_mass_verify_numpy,
)


@dataclass(frozen=True)
class DistributionAuditResult:
    mode: str
    num_trials: int
    vocab_size: int
    empirical_tvd: float
    max_tvd_bound: float
    passed: bool
    mean_accepted_tokens: float


@dataclass(frozen=True)
class LogitDriftAuditResult:
    kv_mode: str
    num_positions: int
    mean_kl_nats: float
    p99_kl_nats: float
    top1_agreement_rate: float
    mean_top5_overlap: float
    max_abs_logit_diff: float
    passed: bool


def _normalize_rows(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must contain finite nonnegative weights")
    peak = values.max(axis=-1, keepdims=True)
    if np.any(peak == 0):
        raise ValueError(f"{name} must have positive mass in every row")
    scaled = values / peak
    return scaled / scaled.sum(axis=-1, keepdims=True)


def compute_categorical_tvd(empirical_counts: np.ndarray, target_probs: np.ndarray) -> float:
    """Half the L1 distance from normalized counts to the target distribution."""
    counts, target = np.asarray(empirical_counts), np.asarray(target_probs)
    if counts.ndim != 1 or counts.shape != target.shape:
        raise ValueError("counts and target probabilities must be matching vocab vectors")
    return float(0.5 * np.abs(
        _normalize_rows(counts, "empirical_counts") - _normalize_rows(target, "target_probs")
    ).sum())


def _logit_rows(logits: np.ndarray) -> np.ndarray:
    rows = np.asarray(logits, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.ndim != 2 or not rows.size or not np.all(np.isfinite(rows)):
        raise ValueError("logits must be finite nonempty (positions, vocab) arrays or vocab vectors")
    return rows


def compute_logit_kl_and_agreement(
    reference_logits: np.ndarray,
    candidate_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, float]:
    """Measure forward KL, ranking agreement and logit drift over paired positions.

    Top-k overlap is the fraction of shared token IDs (k capped at vocab size).
    Margin drift is the largest change in the reference top token's logit
    gap to any token in either top-k set or immediately outside either set,
    measured after temperature scaling. Unlike raw drift it ignores an
    additive shift to a whole row.
    """
    ref, cand = _logit_rows(reference_logits), _logit_rows(candidate_logits)
    if ref.shape != cand.shape:
        raise ValueError("reference and candidate logits must have matching shapes")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    k = min(index(top_k), ref.shape[-1])
    if k <= 0:
        raise ValueError("top_k must be positive")

    # Center before dividing by temperature, and use log probabilities for
    # candidate tails: exp(log_q) may underflow even though log_q is finite.
    def log_softmax(rows: np.ndarray) -> np.ndarray:
        centered = (rows - rows.max(axis=-1, keepdims=True)) / temperature
        return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))

    with np.errstate(over="ignore", invalid="ignore"):
        log_p, log_q = log_softmax(ref), log_softmax(cand)
        p = np.exp(log_p)
        kl_terms = np.zeros_like(p)
        np.multiply(p, log_p - log_q, out=kl_terms, where=p > 0)
        kl = np.maximum(kl_terms.sum(axis=-1), 0.0)
        raw_drift = np.abs(cand - ref)

    # Stable token-ID tie breaking matches argmax's first-token tie policy.
    ref_rank = np.argsort(-ref, axis=-1, kind="stable")[:, :k + 1]
    cand_rank = np.argsort(-cand, axis=-1, kind="stable")[:, :k + 1]
    rows = np.arange(ref.shape[0])[:, None]
    in_candidate = np.zeros(ref.shape, dtype=bool)
    in_candidate[rows, cand_rank[:, :k]] = True
    pivot = ref_rank[:, :1]
    chosen = np.concatenate((ref_rank, cand_rank), axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        # Subtract each row's pivot before taking differences so large shared
        # offsets don't swallow a small, otherwise representable pairwise gap.
        gap_drift = np.abs(
            (cand[rows, chosen] - cand[rows, pivot]) -
            (ref[rows, chosen] - ref[rows, pivot])
        ) / temperature

    # Interpolate the empirical 99th percentile without NumPy's inf-inf
    # subtraction when an extreme logit gap exceeds float64's range.
    rank99 = 0.99 * (kl.size - 1)
    tail = np.partition(kl, (int(rank99), ceil(rank99)))
    lower, upper = tail[int(rank99)], tail[ceil(rank99)]
    p99 = upper if lower == upper or not np.isfinite(upper) else lower + (rank99 % 1) * (upper - lower)
    return {
        "mean_kl_nats": float(kl.mean()),
        "p99_kl_nats": float(p99),
        "top1_agreement_rate": float(np.mean(ref_rank[:, 0] == cand_rank[:, 0])),
        "mean_topk_overlap": float(np.mean(in_candidate[rows, ref_rank[:, :k]])),
        "max_abs_logit_diff": float(np.max(raw_drift)),
        "max_topk_logit_margin_diff": float(np.max(gap_drift)),
    }


def _target_rows(target_probs: np.ndarray, num_rows: int) -> np.ndarray:
    p = np.asarray(target_probs, dtype=np.float64)
    if p.ndim == 1:
        return np.broadcast_to(_normalize_rows(p, "target_probs"), (num_rows, p.size))
    if p.ndim != 2 or p.shape[0] != num_rows:
        raise ValueError(f"target_probs must be a vocab vector or have {num_rows} rows")
    return _normalize_rows(p, "target_probs")


def _draft_ids(tokens: Sequence[int], vocab_size: int) -> np.ndarray:
    ids = np.asarray([index(token) for token in tokens], dtype=np.int64)
    if np.any((ids < 0) | (ids >= vocab_size)):
        raise ValueError("draft token is outside the target vocabulary")
    return ids


def _batch_size(num_trials: int, entries_per_trial: int) -> int:
    # Keep replay independent of available accelerator memory, including for
    # full-vocabulary inputs. A single very wide trial is the minimum slice.
    return min(num_trials, max(1, 1_000_000 // entries_per_trial))


def _positive_trials(num_trials: int) -> int:
    n = index(num_trials)
    if n <= 0:
        raise ValueError("num_trials must be positive")
    return n


def _mc_tvd_bound(p: np.ndarray, num_trials: int) -> float:
    # E|p_hat - p| <= std(p_hat) per token, then one changed draw
    # affects TVD by at most 1/N. McDiarmid gives a 1e-5 upper tail.
    expected_tvd_bound = 0.5 * np.sqrt(p * (1.0 - p) / num_trials).sum()
    return min(1.0, float(expected_tvd_bound) + sqrt(log(1e5) / (2 * num_trials)))


def _distribution_result(
    mode: str, p: np.ndarray, counts: np.ndarray, accepted: int,
    num_trials: int, tvd_bound: float, *, analytical_ok: bool = True,
) -> DistributionAuditResult:
    tvd = compute_categorical_tvd(counts, p)
    return DistributionAuditResult(
        mode, num_trials, p.size, tvd, tvd_bound,
        bool(analytical_ok and tvd <= tvd_bound and not counts[p == 0].any()),
        accepted / num_trials,
    )


class LeviathanDistributionVerifierV3:
    """Seeded CPU-friendly first-emitted-token audits (not joint sequence tests)."""

    def verify_chain_point_mass_exactness(
        self,
        target_probs: np.ndarray,
        draft_tokens: Sequence[int],
        *,
        num_trials: int = 20_000,
        seed: int = 0,
        max_tvd_sigma: float = 4.5,
    ) -> DistributionAuditResult:
        """Replay deterministic drafts against a shared vector or (K+1, V) target.

        The requested sigma budget is an RMS fluctuation scale, not a
        vocab-independent confidence interval for L1 error. Use a larger sigma
        for wide, diffuse targets; a 1e-12 numerical floor covers point masses.
        """
        n = _positive_trials(num_trials)
        if not np.isfinite(max_tvd_sigma) or max_tvd_sigma < 0:
            raise ValueError("max_tvd_sigma must be finite and nonnegative")
        if len(draft_tokens) == 0:
            raise ValueError("point-mass verification requires at least one draft token")
        target = _target_rows(target_probs, len(draft_tokens) + 1)
        vocab = target.shape[-1]
        draft = _draft_ids(draft_tokens, vocab)
        counts = np.zeros(vocab, dtype=np.int64)
        accepted = 0
        rng = np.random.default_rng(seed)
        batch_size = _batch_size(n, target.size)
        for start in range(0, n, batch_size):
            b = min(batch_size, n - start)
            emitted, n_accepted = leviathan_point_mass_verify_numpy(
                np.broadcast_to(target, (b, *target.shape)),
                np.broadcast_to(draft, (b, draft.size)),
                rng,
            )
            counts += np.bincount(emitted[:, 0], minlength=vocab)
            accepted += int(np.sum(n_accepted))
        p = target[0]
        bound = float(max_tvd_sigma * sqrt(np.sum(p * (1.0 - p)) / n) + 1e-12)
        return _distribution_result("chain_point_mass", p, counts, accepted, n, bound)

    def verify_general_leviathan_step_exactness(
        self,
        target_probs: np.ndarray,
        draft_probs: np.ndarray,
        *,
        num_trials: int = 25_000,
        seed: int = 0,
    ) -> DistributionAuditResult:
        """Check the analytical marginal and sample the actual accept/residual mixture.

        Supply aligned target/draft vectors, including zeros for tokens outside
        either nucleus. The acceptance rate is the overlap sum(min(p, q)).
        """
        n = _positive_trials(num_trials)
        p, q = np.asarray(target_probs), np.asarray(draft_probs)
        if p.ndim != 1 or q.shape != p.shape:
            raise ValueError("target and draft probabilities must be matching vocab vectors")
        p, q = _normalize_rows(p, "target_probs"), _normalize_rows(q, "draft_probs")
        accepted_mass = np.minimum(p, q)
        acc_prob = np.divide(accepted_mass, q, out=np.zeros_like(p), where=q > 0)
        residual_mass = np.maximum(p - q, 0.0)
        total_residual = residual_mass.sum()
        residual = residual_mass / total_residual if total_residual else residual_mass
        marginal = accepted_mass + (1.0 - accepted_mass.sum()) * residual
        analytical_ok = bool(np.max(np.abs(marginal - p)) < 1e-12)

        rng = np.random.default_rng(seed)
        emitted = rng.choice(p.size, size=n, p=q)
        rejects = rng.random(n) >= acc_prob[emitted]
        num_rejects = int(rejects.sum())
        if num_rejects:
            emitted[rejects] = rng.choice(p.size, size=num_rejects, p=residual)
        counts = np.bincount(emitted, minlength=p.size)
        return _distribution_result(
            "general_leviathan", p, counts, n - num_rejects, n, _mc_tvd_bound(p, n),
            analytical_ok=analytical_ok,
        )

    def verify_tree_leviathan_step_exactness(
        self,
        target_probs: np.ndarray,
        draft_branches: Sequence[Sequence[int]],
        *,
        topology_id: int = 1,
        num_trials: int = 15_000,
        seed: int = 0,
    ) -> DistributionAuditResult:
        """Replay the JAX tree bridge with fixed proposals (one-hot node rows).

        Topology 0 takes one seven-token branch; topology 1 takes primary and
        secondary branches of four and three tokens, excluding the anchor.
        Supply a shared target vector or (8, V) target rows in tree-node order.
        Each rejection passes the leftover unconditional mass to the next
        sibling, so the same one-step identity composes across siblings.
        """
        n = _positive_trials(num_trials)
        if topology_id == 0:
            parents, branch_lengths = TreeVerifyTopologyV3.CHAIN_8, (7,)
        elif topology_id == 1:
            parents, branch_lengths = TreeVerifyTopologyV3.TOP2_BRANCHED_8, (4, 3)
        else:
            raise ValueError(f"unknown tree topology_id: {topology_id}")
        if tuple(len(branch) for branch in draft_branches) != branch_lengths:
            raise ValueError(f"topology {topology_id} requires branch lengths {branch_lengths}")
        target = _target_rows(target_probs, len(parents))
        vocab = target.shape[-1]
        tokens = _draft_ids([0] + [token for branch in draft_branches for token in branch], vocab)

        import jax
        import jax.numpy as jnp
        from models.inkling2_small.serving.tree_spec_bridge import verify_tree_leviathan_jax

        batch_size = _batch_size(n, target.size)
        target_batch = jnp.broadcast_to(jnp.asarray(target, dtype=jnp.float32), (batch_size, *target.shape))
        draft = jax.nn.one_hot(jnp.asarray(tokens, dtype=jnp.int32), vocab, dtype=jnp.float32)
        draft_batch = jnp.broadcast_to(draft, target_batch.shape)
        token_batch = jnp.broadcast_to(jnp.asarray(tokens, dtype=jnp.int32), (batch_size, len(parents)))
        greedy = jnp.zeros(batch_size, dtype=bool)
        verify = jax.jit(verify_tree_leviathan_jax, static_argnames=("parent_indices",))
        key = jax.random.PRNGKey(seed)
        counts = np.zeros(vocab, dtype=np.int64)
        accepted = 0
        for start in range(0, n, batch_size):
            b = min(batch_size, n - start)
            emitted, _, n_accepted = verify(
                target_batch, draft_batch, token_batch, greedy,
                jax.random.fold_in(key, start // batch_size), parents,
            )
            counts += np.bincount(np.asarray(emitted[:b, 0]), minlength=vocab)
            accepted += int(np.asarray(n_accepted[:b]).sum())
        p = target[0]
        return _distribution_result("tree_leviathan", p, counts, accepted, n, _mc_tvd_bound(p, n))


class QuantizedKVLogitDriftAuditorV3:
    """Compare aligned replay logits to a full-precision KV reference.

    A position can fail the top-five margin gate even when its argmax and
    top-five membership are unchanged. Raw offsets and overlap are telemetry.
    """

    MAX_TOP5_LOGIT_MARGIN_DIFF = 0.25

    def __init__(
        self,
        *,
        max_mean_kl_nats: float = 0.015,
        max_p99_kl_nats: float = 0.06,
        min_top1_agreement: float = 0.96,
    ):
        if not (np.isfinite(max_mean_kl_nats) and max_mean_kl_nats >= 0):
            raise ValueError("max_mean_kl_nats must be finite and nonnegative")
        if not (np.isfinite(max_p99_kl_nats) and max_p99_kl_nats >= 0):
            raise ValueError("max_p99_kl_nats must be finite and nonnegative")
        if not 0 <= min_top1_agreement <= 1:
            raise ValueError("min_top1_agreement must be in [0, 1]")
        self.max_mean_kl_nats = max_mean_kl_nats
        self.max_p99_kl_nats = max_p99_kl_nats
        self.min_top1_agreement = min_top1_agreement

    def audit_logits(
        self,
        kv_mode: str,
        reference_logits: np.ndarray,
        candidate_logits: np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> LogitDriftAuditResult:
        """Gate int8, FWHT int4 or hybrid int4 logits against the reference."""
        ref = np.asarray(reference_logits)
        metrics = compute_logit_kl_and_agreement(ref, candidate_logits, temperature=temperature)
        passed = (
            metrics["mean_kl_nats"] <= self.max_mean_kl_nats
            and metrics["p99_kl_nats"] <= self.max_p99_kl_nats
            and metrics["top1_agreement_rate"] >= self.min_top1_agreement
            and metrics["max_topk_logit_margin_diff"] <= self.MAX_TOP5_LOGIT_MARGIN_DIFF
        )
        return LogitDriftAuditResult(
            kv_mode, 1 if ref.ndim == 1 else ref.shape[0],
            metrics["mean_kl_nats"], metrics["p99_kl_nats"], metrics["top1_agreement_rate"],
            metrics["mean_topk_overlap"], metrics["max_abs_logit_diff"], bool(passed),
        )
