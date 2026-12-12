"""Format and calibrate streamed token probabilities using only device top-K data."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import exp, fsum, inf, isfinite, log, log1p
from operator import index
from typing import Any


_VOCAB_SIZE = 201_088
_GREEDY_THRESHOLD = 1e-5
_UNAVAILABLE_LOGPROB = -9999.0


@dataclass(frozen=True)
class TopTokenLogprob:
    token: str
    token_id: int
    logprob: float
    utf8_bytes: tuple[int, ...]


@dataclass(frozen=True)
class EmittedTokenLogprobEntry:
    token: str
    token_id: int
    logprob: float
    utf8_bytes: tuple[int, ...]
    top_logprobs: tuple[TopTokenLogprob, ...]
    top1_top2_margin: float
    truncated_entropy_nats: float


@dataclass(frozen=True)
class SequenceConfidenceSummaryV3:
    token_count: int
    mean_logprob: float
    perplexity: float
    min_logprob: float
    mean_top1_top2_margin: float
    mean_entropy_nats: float
    low_confidence_token_count: int
    uncertainty_flag: bool


def _scaled_difference(score: float, peak: float, divisor: float) -> float:
    delta = score - peak
    # Subtract first to preserve precision near the peak. Opposite-sign
    # extremes can overflow that subtraction but still have a finite scaled gap.
    if isfinite(delta):
        return delta / divisor
    return score / divisor - peak / divisor


def compute_topk_logprobs_from_logits(
    chosen_token_id: int,
    top_ids: Sequence[int],
    top_logits: Sequence[float],
    *,
    chosen_logit: float | None = None,
    temperature: float = 1.0,
    top_k_return: int = 5,
    vocab_size: int = _VOCAB_SIZE,
    include_tail_bound: bool = False,
    logsumexp_override: float | None = None,
) -> tuple[float, list[tuple[int, float]], float, float]:
    """Score a chosen token and ranked alternatives from finite, unique top-K logits.

    By default the denominator is over the supplied candidates only. A known
    logit for a chosen token outside K uses that same denominator and is not
    added to the alternatives. With no known chosen logit, return OpenAI's
    unavailable marker (-9999). An exact override is the log partition after
    temperature scaling; it takes precedence over the optional tail bound.

    The margin is the top-two scaled logit gap (zero when no runner-up was
    supplied). Entropy counts contributions from supplied candidates only,
    using the selected normalizer, and is independent of top_k_return.
    """
    chosen = index(chosen_token_id)
    vocab_size = index(vocab_size)
    top_k_return = index(top_k_return)
    count = len(top_ids)
    if vocab_size < 1 or not 0 <= chosen < vocab_size:
        raise ValueError("chosen token ID must be within the vocabulary")
    if count != len(top_logits) or not 0 < count <= vocab_size:
        raise ValueError("top IDs and logits must have matching nonempty lengths within the vocabulary")
    if top_k_return < 0:
        raise ValueError("top_k_return must be nonnegative")
    temperature = float(temperature)
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")

    by_id = {}
    for token_id, logit in zip(top_ids, top_logits):
        token_id = index(token_id)
        score = float(logit)
        if not 0 <= token_id < vocab_size or token_id in by_id:
            raise ValueError("top token IDs must be distinct and within the vocabulary")
        if not isfinite(score):
            raise ValueError("top logits must be finite")
        by_id[token_id] = score
    ranked = sorted(by_id.items(), key=lambda pair: (-pair[1], pair[0]))
    peak = ranked[0][1]

    # The engine treats tiny temperatures as greedy. Report raw model
    # confidence on that path instead of collapsing it to a point mass.
    divisor = temperature if temperature > _GREEDY_THRESHOLD else 1.0
    shifted = [_scaled_difference(score, peak, divisor) for _, score in ranked]
    weights = [exp(score) for score in shifted]
    # The leading weight is exactly one; log1p preserves tiny competitor mass.
    top_log_z = log1p(fsum(weights[1:]))
    log_z = top_log_z
    if logsumexp_override is not None:
        exact = float(logsumexp_override)
        log_z = exact - peak / divisor
        if not isfinite(log_z):
            raise ValueError("logsumexp_override must be finite on the scaled logit axis")
        # A device f32 log partition may round down by an ulp. The known
        # candidates impose a lower bound on any full-vocabulary partition.
        if top_log_z - log_z > 1e-7 * max(1.0, abs(exact)):
            raise ValueError("logsumexp_override is smaller than the top-K log partition")
        log_z = max(log_z, top_log_z)
    elif include_tail_bound and count < vocab_size:
        # Every unseen logit is at most the last supplied top-K score.
        tail_log_mass = log(vocab_size - count) + shifted[-1]
        large = max(log_z, tail_log_mass)
        log_z = large + log1p(exp(min(log_z, tail_log_mass) - large))

    selected_score = by_id.get(chosen)
    if selected_score is None and chosen_logit is not None:
        selected_score = float(chosen_logit)
        if not isfinite(selected_score):
            raise ValueError("chosen_logit must be finite")
    chosen_lp = (
        _UNAVAILABLE_LOGPROB if selected_score is None
        else _scaled_difference(selected_score, peak, divisor) - log_z
    )
    if chosen_lp > 0:
        raise ValueError("chosen logit exceeds the log partition")

    alternatives = [
        (token_id, shift - log_z)
        for (token_id, _), shift in zip(ranked[:top_k_return], shifted)
    ]
    normalizer = exp(-log_z)
    entropy = fsum(
        (log_z - shift) * (weight * normalizer)
        for shift, weight in zip(shifted, weights)
        if weight and normalizer
    )
    margin = -shifted[1] if count > 1 else 0.0
    return chosen_lp, alternatives, margin, entropy


def _openai_token(entry: TopTokenLogprob | EmittedTokenLogprobEntry) -> dict[str, Any]:
    return {
        "token": entry.token,
        # An unrepresentably small probability cannot be sent as non-JSON Infinity.
        "logprob": entry.logprob if isfinite(entry.logprob) else _UNAVAILABLE_LOGPROB,
        "bytes": list(entry.utf8_bytes),
    }


def _openai_entry(entry: EmittedTokenLogprobEntry) -> dict[str, Any]:
    return {
        **_openai_token(entry),
        "top_logprobs": [_openai_token(token) for token in entry.top_logprobs],
    }


class StreamingLogprobsAssemblerV3:
    """Accumulate one completion; the resolver supplies token bytes before decoding."""

    def __init__(
        self,
        token_piece_resolver: Callable[[int], bytes | str],
        *,
        top_logprobs: int = 0,
        low_confidence_logprob_threshold: float = -2.5,
        uncertainty_mean_logprob_threshold: float = -1.2,
    ) -> None:
        self._top_logprobs = index(top_logprobs)
        if not 0 <= self._top_logprobs <= 20:
            raise ValueError("top_logprobs must be between 0 and 20")
        if not all(isfinite(value) for value in (
            low_confidence_logprob_threshold, uncertainty_mean_logprob_threshold
        )):
            raise ValueError("confidence thresholds must be finite")
        self._resolve = token_piece_resolver
        self._low_threshold = low_confidence_logprob_threshold
        self._uncertainty_threshold = uncertainty_mean_logprob_threshold
        self._entries: list[EmittedTokenLogprobEntry] = []

    def _resolve_piece(self, token_id: int) -> tuple[str, tuple[int, ...]]:
        piece = self._resolve(token_id)
        if isinstance(piece, bytes):
            return piece.decode("utf-8", errors="replace"), tuple(piece)
        if isinstance(piece, str):
            return piece, tuple(piece.encode("utf-8"))
        raise TypeError("token_piece_resolver must return bytes or str")

    def append_step(
        self,
        chosen_token_id: int,
        top_ids: Sequence[int],
        top_logits: Sequence[float],
        *,
        chosen_logit: float | None = None,
        temperature: float = 1.0,
        logsumexp_override: float | None = None,
    ) -> EmittedTokenLogprobEntry:
        """Append one emitted token and its requested alternatives."""
        chosen = index(chosen_token_id)
        lp, alternatives, margin, entropy = compute_topk_logprobs_from_logits(
            chosen, top_ids, top_logits,
            chosen_logit=chosen_logit, temperature=temperature,
            top_k_return=self._top_logprobs, logsumexp_override=logsumexp_override,
        )
        text, raw = self._resolve_piece(chosen)
        top = []
        for token_id, logprob in alternatives:
            alt_text, alt_raw = (text, raw) if token_id == chosen else self._resolve_piece(token_id)
            top.append(TopTokenLogprob(alt_text, token_id, logprob, alt_raw))
        entry = EmittedTokenLogprobEntry(text, chosen, lp, raw, tuple(top), margin, entropy)
        self._entries.append(entry)
        return entry

    @staticmethod
    def to_openai_delta_logprobs(entry: EmittedTokenLogprobEntry) -> dict[str, Any]:
        return {"content": [_openai_entry(entry)]}

    def to_openai_final_logprobs(self) -> dict[str, Any]:
        return {"content": [_openai_entry(entry) for entry in self._entries]}

    def summarize_confidence(self) -> SequenceConfidenceSummaryV3:
        """Compute sequence statistics and apply thresholds to emitted logprobs."""
        count = len(self._entries)
        if not count:
            return SequenceConfidenceSummaryV3(0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, False)
        mean = fsum(entry.logprob / count for entry in self._entries)
        try:
            perplexity = exp(-mean)
        except OverflowError:
            perplexity = inf
        return SequenceConfidenceSummaryV3(
            token_count=count,
            mean_logprob=mean,
            perplexity=perplexity,
            min_logprob=min(entry.logprob for entry in self._entries),
            mean_top1_top2_margin=fsum(entry.top1_top2_margin / count for entry in self._entries),
            mean_entropy_nats=fsum(entry.truncated_entropy_nats / count for entry in self._entries),
            low_confidence_token_count=sum(
                entry.logprob < self._low_threshold for entry in self._entries
            ),
            uncertainty_flag=mean < self._uncertainty_threshold,
        )
