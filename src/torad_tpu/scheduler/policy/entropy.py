# cython: annotation_typing=False
"""CPU sampling modifiers and exact speculative rejection on supplied candidates."""

from __future__ import annotations

import math
from collections import ChainMap, Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np


_GREEDY_TEMPERATURE = 1e-5


def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class SamplingParamsV3:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    logit_bias: Mapping[int, float] | None = None

    def __post_init__(self) -> None:
        for name in ("temperature", "top_p", "min_p", "frequency_penalty", "presence_penalty", "repetition_penalty"):
            object.__setattr__(self, name, _finite_float(name, getattr(self, name)))
        object.__setattr__(self, "top_k", _nonnegative_int("top_k", self.top_k))
        if self.temperature < 0:
            raise ValueError("temperature must be nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if not -2 <= self.frequency_penalty <= 2 or not -2 <= self.presence_penalty <= 2:
            raise ValueError("frequency_penalty and presence_penalty must be in [-2, 2]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if self.logit_bias is not None:
            if not isinstance(self.logit_bias, Mapping):
                raise ValueError("logit_bias must be a mapping")
            bias = {}
            for token, value in self.logit_bias.items():
                token = _nonnegative_int("logit_bias token ID", token)
                number = _finite_float("logit_bias value", value)
                if not -100 <= number <= 100:
                    raise ValueError("logit_bias values must be in [-100, 100]")
                bias[token] = number
            object.__setattr__(self, "logit_bias", bias)

    @property
    def has_custom_modifiers(self) -> bool:
        return bool(
            self.min_p > 0 or self.top_k > 0 or self.frequency_penalty or self.presence_penalty
            or self.repetition_penalty != 1.0 or self.logit_bias
        )


def parse_request_sampling_params(
    body: Mapping[str, Any], *, default_temperature: float = 0.0,
    default_top_p: float = 0.95, vocab_size: int = 201_088,
) -> SamplingParamsV3:
    """Validate request modifiers, including the vocabulary bounds of bias IDs."""
    vocab_size = _nonnegative_int("vocab_size", vocab_size)
    if vocab_size == 0:
        raise ValueError("vocab_size must be positive")

    def option(name: str, default: Any) -> Any:
        value = body.get(name)
        return default if value is None else value

    raw_bias = body.get("logit_bias")
    bias = None
    if raw_bias is not None:
        if not isinstance(raw_bias, Mapping):
            raise ValueError("logit_bias must be a mapping")
        bias = {}
        for token, val in raw_bias.items():
            if isinstance(token, str):
                try:
                    token = int(token, 10)
                except ValueError as exc:
                    raise ValueError("logit_bias token IDs must be integers") from exc
            token = _nonnegative_int("logit_bias token ID", token)
            if token >= vocab_size:
                raise ValueError("logit_bias token ID is outside the vocabulary")
            value = _finite_float("logit_bias value", val)
            bias[token] = min(100.0, max(-100.0, value))
    return SamplingParamsV3(
        temperature=option("temperature", default_temperature), top_p=option("top_p", default_top_p),
        top_k=option("top_k", 0), min_p=option("min_p", 0.0), frequency_penalty=option("frequency_penalty", 0.0),
        presence_penalty=option("presence_penalty", 0.0), repetition_penalty=option("repetition_penalty", 1.0),
        logit_bias=bias,
    )


def apply_penalties_and_filters_topk(
    candidate_ids: np.ndarray, candidate_logits: np.ndarray, params: SamplingParamsV3,
    *, token_counts: Mapping[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted IDs and their normalized float64 probabilities.

    The supplied candidates define the target support. To reproduce a full-vocab
    sampler, pass all tokens that could survive the modifiers, including any that
    would only enter top-k after bias or penalties are applied.
    """
    ids = np.asarray(candidate_ids)
    logits = np.asarray(candidate_logits)
    if ids.ndim != 1 or ids.shape != logits.shape or not ids.size:
        raise ValueError("candidate IDs and logits must be nonempty, matching 1-D arrays")
    if ids.dtype.kind not in "iu" or (ids < 0).any() or np.unique(ids).size != ids.size:
        raise ValueError("candidate IDs must be unique nonnegative integers")
    if logits.dtype.kind not in "fiu" and logits.dtype.name != "bfloat16":
        raise ValueError("candidate logits must be real numbers")
    scores = logits.astype(np.float64, copy=True)
    masked = np.isneginf(scores)
    if np.isnan(scores).any() or np.isposinf(scores).any() or masked.all():
        raise ValueError("candidate logits must have finite support and no NaN or positive infinity")

    with np.errstate(over="ignore", invalid="ignore"):
        if params.logit_bias:
            scores += np.fromiter((params.logit_bias.get(int(token), 0.0) for token in ids), np.float64, ids.size)
        if token_counts and (params.repetition_penalty != 1 or params.frequency_penalty or params.presence_penalty):
            counts = np.fromiter((token_counts.get(int(token), 0) for token in ids), np.float64, ids.size)
            seen = (counts > 0) & ~masked
            if params.repetition_penalty != 1:
                positive = seen & (scores > 0)
                scores[positive] /= params.repetition_penalty
                scores[seen & ~positive] *= params.repetition_penalty
            scores[seen] -= params.frequency_penalty * counts[seen] + params.presence_penalty
    if not np.isfinite(scores[~masked]).all():
        raise ValueError("sampling modifiers produced a nonfinite logit")
    if params.temperature <= _GREEDY_TEMPERATURE:
        index = int(np.argmax(scores))
        return ids[index:index + 1].copy(), np.ones(1, dtype=np.float64)

    order = np.argsort(-scores, kind="stable")
    if params.top_k:
        order = order[:params.top_k]
    ranked_scores = scores[order]
    with np.errstate(over="ignore", under="ignore"):
        # Shift first for small temperatures. Scale first for large ones so
        # subtracting two extreme finite logits cannot discard valid mass.
        if params.temperature > 1:
            ranked_scores /= params.temperature
            weights = np.exp(ranked_scores - ranked_scores[0])
        else:
            weights = np.exp((ranked_scores - ranked_scores[0]) / params.temperature)
    keep = (weights > 0) & (weights >= params.min_p * weights[0])
    order, weights = order[keep], weights[keep]
    if params.top_p < 1:
        cumulative = np.cumsum(weights)
        count = int(np.searchsorted(cumulative, params.top_p * cumulative[-1], side="left")) + 1
        order, weights = order[:count], weights[:count]
    return ids[order], weights / weights.sum()


def _proposal_rows(
    drafts: tuple[int, ...], draft_probs: Sequence[float] | None,
    draft_distributions: Sequence[Mapping[int, float]] | None,
) -> list[tuple[float, dict[int, float] | None]]:
    if draft_probs is not None and len(draft_probs) != len(drafts):
        raise ValueError("draft_probs must contain one probability per draft token")
    if draft_distributions is not None and len(draft_distributions) != len(drafts):
        raise ValueError("draft_distributions must contain one row per draft token")

    rows: list[tuple[float, dict[int, float] | None]] = []
    for index, token in enumerate(drafts):
        scalar = None if draft_probs is None else _finite_float("draft probability", draft_probs[index])
        if scalar is not None and not 0 < scalar <= 1:
            raise ValueError("each proposed token must have draft probability in (0, 1]")
        if draft_distributions is None:
            if scalar is not None and scalar != 1:
                raise ValueError("a stochastic draft requires its full draft distribution")
            rows.append((1.0, None))
            continue

        raw = draft_distributions[index]
        if not isinstance(raw, Mapping):
            raise ValueError("each draft distribution must map token IDs to probabilities")
        q = {}
        for key, value in raw.items():
            key = _nonnegative_int("draft distribution token ID", key)
            probability = _finite_float("draft distribution probability", value)
            if not 0 <= probability <= 1:
                raise ValueError("draft distribution probabilities must be in [0, 1]")
            q[key] = probability
        mass = math.fsum(q.values())
        if not math.isclose(mass, 1, rel_tol=1e-6):
            raise ValueError("each draft distribution must sum to 1")
        q = {key: value / mass for key, value in q.items()}
        prob = q.get(token, 0.0)
        if prob <= 0:
            raise ValueError("the proposed draft token must have positive probability")
        if scalar is not None and not math.isclose(scalar, prob, rel_tol=1e-6):
            raise ValueError("draft_probs must match the supplied draft distributions")
        rows.append((prob, q))
    return rows


class AdaptiveSamplingFilterV3:
    """Track emitted-token counts for one session."""

    def __init__(
        self, params: SamplingParamsV3, *, prompt_tokens: Sequence[int] = (),
        include_prompt_in_penalties: bool = False, rng: np.random.Generator | None = None,
    ):
        self._params = params
        self._rng = np.random.default_rng() if rng is None else rng
        self._counts = (
            dict(Counter(_nonnegative_int("prompt token ID", token) for token in prompt_tokens))
            if include_prompt_in_penalties else {}
        )

    def _draw(self, ids: np.ndarray, probabilities: np.ndarray) -> int:
        return int(ids[0]) if ids.size == 1 else int(self._rng.choice(ids, p=probabilities))

    def sample_one(self, candidate_ids: np.ndarray, candidate_logits: np.ndarray) -> int:
        ids, probabilities = apply_penalties_and_filters_topk(
            candidate_ids, candidate_logits, self._params, token_counts=self._counts,
        )
        token = self._draw(ids, probabilities)
        self._counts[token] = self._counts.get(token, 0) + 1
        return token

    def verify_draft_chain_exact(
        self, draft_tokens: Sequence[int], step_candidate_ids: np.ndarray, step_candidate_logits: np.ndarray,
        *, draft_probs: Sequence[float] | None = None,
        draft_distributions: Sequence[Mapping[int, float]] | None = None,
    ) -> tuple[int, ...]:
        """Verify against conditional target rows and commit only emitted tokens.

        Scalar draft probabilities suffice for point-mass proposals. For a
        stochastic proposal, supply its full distribution by token ID (including
        support outside the target candidates): knowing q(d) is enough to accept
        d, but not to compute the rejection distribution max(0, p - q).
        """
        drafts = tuple(_nonnegative_int("draft token ID", token) for token in draft_tokens)
        all_ids, all_logits = np.asarray(step_candidate_ids), np.asarray(step_candidate_logits)
        if (all_ids.ndim != 2 or all_logits.shape != all_ids.shape
                or all_ids.shape[0] != len(drafts) + 1 or all_ids.shape[1] == 0):
            raise ValueError("candidate arrays must have matching shape (len(draft_tokens) + 1, K), K > 0")
        proposals = _proposal_rows(drafts, draft_probs, draft_distributions)

        # Overlay only changed counts. A failed call emits nothing, so it must
        # not leave behind the accepted prefix in the session history.
        changes: dict[int, int] = {}
        counts = ChainMap(changes, self._counts)
        emitted = []
        for index, (draft, (q_draft, q)) in enumerate(zip(drafts, proposals)):
            ids, p = apply_penalties_and_filters_topk(
                all_ids[index], all_logits[index], self._params, token_counts=counts,
            )
            match = ids == draft
            p_draft = float(p[match].sum())
            if p_draft >= q_draft or (p_draft > 0 and self._rng.random() < p_draft / q_draft):
                emitted.append(draft)
                changes[draft] = counts.get(draft, 0) + 1
                continue

            # Point-mass rejection is just removal of the proposed ID.
            if q is None:
                p[match] = 0.0
            else:
                q_aligned = np.fromiter((q.get(int(token), 0.0) for token in ids), np.float64, ids.size)
                p = np.maximum(p - q_aligned, 0.0)
            mass = float(p.sum())
            if mass <= 0:
                raise RuntimeError("rejected draft has no positive residual probability")
            token = self._draw(ids, p / mass)
            break
        else:
            ids, p = apply_penalties_and_filters_topk(
                all_ids[-1], all_logits[-1], self._params, token_counts=counts,
            )
            token = self._draw(ids, p)

        emitted.append(token)
        changes[token] = counts.get(token, 0) + 1
        self._counts.update(changes)
        return tuple(emitted)
