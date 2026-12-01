# cython: annotation_typing=False
"""Host-side goodput policy for the prewarmed Q=1 / Q<=8 TPU v5p-8 paths.

Depth is a count of active draft nodes, not an XLA shape. A positive depth can
be applied as a prefix mask to the seven draft slots (the anchor is separate).
Tree actions use all seven nodes: four on the primary path, three on the rescue
path. The controller consumes mean *emitted* tokens per live slot, including
the target's bonus or correction token, as in the verifier's `n_accepts`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any, Literal

import numpy as np


SpecTaskRegime = Literal["tool_json", "code_pld", "reasoning", "prose"]

_CHAIN = 0
_TOP2 = 1
_DEPTHS = (0, 3, 5, 7)
_BATCH_BUCKETS = (1, 2, 4, 8, 16, 24, 32)
_ALPHA_PRIOR: dict[SpecTaskRegime, float] = {
    "tool_json": 0.99,
    "code_pld": 0.85,
    "reasoning": 0.55,
    "prose": 0.45,
}
_SECONDARY_PRIOR = 0.5  # Conditional on the primary root missing.
_ALPHA_EMA = 0.25
_LATENCY_EMA = 0.15
_CHAIN_PROBE_INTERVAL = 8


def classify_spec_regime(
    *,
    has_grammar_hint: bool = False,
    pld_matched_order: int = 0,
    in_thinking_block: bool = False,
    temperature: float = 1.0,
) -> SpecTaskRegime:
    """Classify the draft's source; sampling temperature is not a source signal."""
    if has_grammar_hint:
        return "tool_json"
    if pld_matched_order >= 4:
        return "code_pld"
    if in_thinking_block:
        return "reasoning"
    return "prose"


def _batch_bucket(batch_size: int) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for bucket in _BATCH_BUCKETS:
        if batch_size <= bucket:
            return bucket
    return ((batch_size + 7) // 8) * 8


class TPUv5pSpecCostModelV3:
    """TPU step-time prior with measured multiplicative EMA per bucket/depth/tree."""

    def __init__(self) -> None:
        self._scales: dict[tuple[int, int, int], float] = {}

    @staticmethod
    def target_verify_ms(batch_size: int, verify_q: int, seq_len: int) -> float:
        """W4A8 expert bandwidth plus dispatch, MXU/ICI, and KV attention.

        The coupon-collector term mirrors `StepCostTableV3`: with 8 of 384
        experts per token, the expected fraction of experts touched is
        `1 - (1 - 8/384) ** active_tokens`. Coefficients are a cold-start fit
        to the Q=1 and full-verify v5p timings in the repository README.
        """
        active_tokens = batch_size * verify_q
        expert_fraction = 1.0 - (1.0 - 8.0 / 384.0) ** active_tokens
        kv_ms = 0.33 * math.log2(1.0 + seq_len / 4096.0) + 0.05 * (batch_size - 1) * seq_len / 8192.0
        return (
            4.05 + 0.43 * (batch_size - 1)
            + 40.0 * expert_fraction
            + 0.053 * active_tokens + 0.17 * (verify_q - 1)
            + kv_ms
        )

    @classmethod
    def base_q1_ms(cls, batch_size: int, seq_len: int) -> float:
        return cls.target_verify_ms(batch_size, 1, seq_len)

    @staticmethod
    def dspark_draft_ms(batch_size: int, draft_k: int) -> float:
        return (0.55 + 0.035 * batch_size) * draft_k / 7.0

    def _roofline_ms(self, batch_size: int, draft_k: int, seq_len: int) -> float:
        if draft_k == 0:
            return self.base_q1_ms(batch_size, seq_len)
        return self.dspark_draft_ms(batch_size, draft_k) + self.target_verify_ms(batch_size, draft_k + 1, seq_len)

    def estimate_step_ms(
        self, batch_size: int, draft_k: int, *, seq_len: int = 8192, topology_id: int = _CHAIN,
    ) -> float:
        bucket = _batch_bucket(batch_size)
        if draft_k < 0 or seq_len < 0:
            raise ValueError("draft_k and seq_len must be nonnegative")
        return self._roofline_ms(batch_size, draft_k, seq_len) * self._scales.get((bucket, draft_k, topology_id), 1.0)

    def observe_step(
        self, batch_size: int, draft_k: int, *, observed_step_ms: float, seq_len: int = 8192, topology_id: int = _CHAIN,
    ) -> None:
        """Calibrate the matching arm while preserving the roofline's context scaling."""
        if not math.isfinite(observed_step_ms) or observed_step_ms <= 0:
            raise ValueError("observed_step_ms must be finite and positive")
        bucket = _batch_bucket(batch_size)
        if draft_k < 0 or seq_len < 0:
            raise ValueError("draft_k and seq_len must be nonnegative")
        key = (bucket, draft_k, topology_id)
        sample = observed_step_ms / self._roofline_ms(batch_size, draft_k, seq_len)
        prior = self._scales.get(key, 1.0)
        self._scales[key] = prior + _LATENCY_EMA * (sample - prior)

    @staticmethod
    def expected_tokens_chain(alpha: float, draft_k: int) -> float:
        """One target token plus one emission per surviving draft prefix."""
        if alpha >= 1.0 - 1e-6:
            return float(draft_k + 1)
        return (1.0 - alpha ** (draft_k + 1)) / (1.0 - alpha)

    @classmethod
    def implied_alpha_chain(cls, emitted_tokens_mean: float, draft_k: int) -> float:
        """Invert the chain expectation; Q=1 carries no acceptance information."""
        if draft_k <= 0:
            raise ValueError("at least one draft is needed to infer alpha")
        if emitted_tokens_mean <= 1.0:
            return 0.0
        if emitted_tokens_mean >= draft_k + 1:
            return 1.0
        low, high = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (low + high)
            if cls.expected_tokens_chain(mid, draft_k) < emitted_tokens_mean:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    @staticmethod
    def expected_tokens_top2_branched(alpha_primary: float, alpha_secondary: float) -> float:
        """Expected emission from a depth-4 primary and depth-3 rescue path.

        `alpha_secondary` is the chance of accepting the secondary root given a
        primary-root miss. After either root is accepted, continuation edges use
        `alpha_primary`. The two paths are mutually exclusive.
        """
        p = alpha_primary
        prefix_through_three = 1.0 + p * (1.0 + p)
        primary = 1.0 + p * (1.0 + p * prefix_through_three)
        rescue = (1.0 - p) * alpha_secondary
        return primary + rescue * prefix_through_three


@dataclass(frozen=True)
class SpecAction:
    active_draft_k: int
    topology_id: int
    min_survival_threshold: float
    expected_tokens_per_ms: float
    reason: str


def build_active_depth_mask_np(active_draft_k: int, *, max_draft_k: int = 7) -> np.ndarray:
    """Return the fixed-shape draft mask (not including the verify anchor)."""
    if not 0 <= active_draft_k <= max_draft_k:
        raise ValueError("active_draft_k must be within the static draft capacity")
    return np.arange(max_draft_k) < active_draft_k


@dataclass
class _Arm:
    weight: float = 0.0
    reward_sum: float = 0.0


@dataclass
class _Cell:
    alpha: float
    learned_alpha: bool = False
    steps_without_chain: int = 0
    observations: int = 0
    realized_sum: float = 0.0
    arms: dict[tuple[int, int], _Arm] = field(default_factory=dict)
    selections: dict[tuple[int, int], int] = field(default_factory=dict)


class OnlineSpecDepthAutotunerV3:
    """Discounted UCB over prewarmed depths and the two Q=8 tree topologies.

    Per-arm reward is realized tokens/ms divided by the analytical prediction
    at observation time. This lets fresh acceptance and context move the
    throughput prediction without waiting for stale raw rewards to decay.
    """

    def __init__(
        self,
        allowed_depths: tuple[int, ...] = _DEPTHS,
        discount_gamma: float = 0.97,
        exploration_c: float = 0.08,
    ) -> None:
        if not allowed_depths or any(k not in _DEPTHS for k in allowed_depths):
            raise ValueError("allowed_depths must be a nonempty subset of (0, 3, 5, 7)")
        if not 0.0 < discount_gamma <= 1.0:
            raise ValueError("discount_gamma must be in (0, 1]")
        if not math.isfinite(exploration_c) or exploration_c < 0:
            raise ValueError("exploration_c must be finite and nonnegative")
        self.allowed_depths = tuple(k for k in _DEPTHS if k in allowed_depths)
        self.discount_gamma = discount_gamma
        self.exploration_c = exploration_c
        self._lock = threading.Lock()
        self._cost = TPUv5pSpecCostModelV3()
        self._cells: dict[tuple[int, SpecTaskRegime], _Cell] = {}

    def _cell(self, bucket: int, regime: SpecTaskRegime) -> _Cell:
        key = (bucket, regime)
        cell = self._cells.get(key)
        if cell is None:
            cell = self._cells[key] = _Cell(_ALPHA_PRIOR[regime])
        return cell

    def _expected(self, alpha: float, k: int, topology: int) -> float:
        if topology == _TOP2:
            return self._cost.expected_tokens_top2_branched(alpha, _SECONDARY_PRIOR)
        return self._cost.expected_tokens_chain(alpha, k)

    def _rate(
        self, cell: _Cell, batch_size: int, seq_len: int, key: tuple[int, int], alpha: float,
    ) -> float:
        k, topology = key
        expected = self._expected(alpha, k, topology)
        arm = cell.arms.get(key)
        if arm is not None:
            observed_rate_sum = arm.reward_sum * expected / self._cost._roofline_ms(batch_size, k, seq_len)
            if arm.weight >= 1.0:
                return observed_rate_sum / arm.weight
        # Use the roofline for missing evidence, not as a permanent vote against measurements.
        prior_rate = expected / self._cost.estimate_step_ms(batch_size, k, seq_len=seq_len, topology_id=topology)
        if arm is None:
            return prior_rate
        return observed_rate_sum + (1.0 - arm.weight) * prior_rate

    def recommend(
        self, batch_size: int, regime: SpecTaskRegime = "prose", *, seq_len: int = 8192,
        has_grammar_hint: bool = False,
    ) -> SpecAction:
        """Pick a prewarmed action; throughput excludes the UCB exploration bonus."""
        bucket = _batch_bucket(batch_size)
        if seq_len < 0:
            raise ValueError("seq_len must be nonnegative")
        if has_grammar_hint:
            regime = "tool_json"
        with self._lock:
            cell = self._cell(bucket, regime)
            if regime == "tool_json":
                key = (self.allowed_depths[-1], _CHAIN)
                rate = self._rate(cell, batch_size, seq_len, key, _ALPHA_PRIOR["tool_json"])
                return self._select(cell, key, rate, "grammar_hint", min_survival=0.05)

            alpha = cell.alpha
            keys = [(k, _CHAIN) for k in self.allowed_depths]
            if 0.38 <= alpha <= 0.68 and 7 in self.allowed_depths:
                keys.append((7, _TOP2))
            rates = {key: self._rate(cell, batch_size, seq_len, key, alpha) for key in keys}

            # Plain decode and branched observations do not identify chain
            # acceptance. Take an informative chain sample before it goes stale.
            if cell.steps_without_chain >= _CHAIN_PROBE_INTERVAL:
                probe = next((key for key in keys if key[0] > 0 and key[1] == _CHAIN), None)
                if probe is not None:
                    return self._select(cell, probe, rates[probe], "acceptance_probe")

            if batch_size >= 24 and alpha < 0.30 and (7, _CHAIN) in rates:
                shallow = [key for key in keys if key[0] <= 3]
                if shallow:
                    best_shallow = max(shallow, key=rates.__getitem__)
                    if rates[best_shallow] > rates[7, _CHAIN]:
                        return self._select(cell, best_shallow, rates[best_shallow], "batch_pressure")
                    keys = [key for key in keys if key[0] > 3]

            log_weight = math.log1p(sum(arm.weight for arm in cell.arms.values()))
            best_score = -math.inf
            best_key = keys[0]
            for key in keys:
                arm = cell.arms.get(key)
                weight = 0.0 if arm is None else arm.weight
                bonus = self.exploration_c * math.sqrt(log_weight / (1.0 + weight))
                score = rates[key] * (1.0 + bonus)
                if score > best_score:
                    best_key, best_score = key, score
            return self._select(cell, best_key, rates[best_key], "discounted_ucb")

    @staticmethod
    def _select(
        cell: _Cell, key: tuple[int, int], rate: float, reason: str, *, min_survival: float = 0.0,
    ) -> SpecAction:
        cell.selections[key] = cell.selections.get(key, 0) + 1
        k, topology = key
        if k > 0 and topology == _CHAIN:
            cell.steps_without_chain = 0
        else:
            cell.steps_without_chain += 1
        return SpecAction(k, topology, min_survival, rate, reason)

    def observe_step(
        self, batch_size: int, regime: SpecTaskRegime, *, active_draft_k: int, topology_id: int,
        accepted_tokens_mean: float, step_ms: float, seq_len: int = 8192,
    ) -> None:
        """Observe live-slot mean emissions including the bonus/correction token.

        Pass the same regime and context length as for recommendation. Only
        chain samples identify its alpha: a tree observation conflates primary
        acceptance with rescue, and Q=1 has no drafts at all.
        """
        bucket = _batch_bucket(batch_size)
        k, key = active_draft_k, (active_draft_k, topology_id)
        if k not in self.allowed_depths or (topology_id != _CHAIN and key != (7, _TOP2)):
            raise ValueError("depth/topology is not a prewarmed action")
        max_emitted = 5 if topology_id == _TOP2 else k + 1
        if not 1.0 <= accepted_tokens_mean <= max_emitted:
            raise ValueError("accepted_tokens_mean must include the target token and fit the topology")
        if not math.isfinite(step_ms) or step_ms <= 0 or seq_len < 0:
            raise ValueError("step_ms must be finite and positive, and seq_len nonnegative")

        with self._lock:
            cell = self._cell(bucket, regime)
            if k > 0 and topology_id == _CHAIN:
                alpha = self._cost.implied_alpha_chain(accepted_tokens_mean, k)
                cell.alpha = cell.alpha + _ALPHA_EMA * (alpha - cell.alpha) if cell.learned_alpha else alpha
                cell.learned_alpha = True
                # At this measured alpha the chain prior emits exactly the observed mean.
                prior_tokens = accepted_tokens_mean
            else:
                prior_tokens = self._expected(cell.alpha, k, topology_id)

            reward = accepted_tokens_mean / step_ms
            normalized = reward * self._cost._roofline_ms(batch_size, k, seq_len) / prior_tokens
            for arm in cell.arms.values():
                arm.reward_sum *= self.discount_gamma
                arm.weight *= self.discount_gamma
            arm = cell.arms.get(key)
            if arm is None:
                arm = cell.arms[key] = _Arm()
            arm.reward_sum += normalized
            arm.weight += 1.0

            cell.observations += 1
            cell.realized_sum += reward
            self._cost.observe_step(batch_size, k, observed_step_ms=step_ms, seq_len=seq_len, topology_id=topology_id)

    @staticmethod
    def build_active_depth_mask_np(active_draft_k: int, *, max_draft_k: int = 7) -> np.ndarray:
        return build_active_depth_mask_np(active_draft_k, max_draft_k=max_draft_k)

    def stats(self) -> dict[str, Any]:
        """Snapshot counts and per-slot realized throughput, partitioned by bucket and task."""
        with self._lock:
            regimes: dict[int, dict[str, Any]] = {}
            selected = observed = plain = branched = 0
            realized_sum = 0.0
            for (bucket, regime), cell in self._cells.items():
                selections = {f"{k}:{topology}": n for (k, topology), n in cell.selections.items()}
                regimes.setdefault(bucket, {})[regime] = {
                    "alpha": cell.alpha,
                    "selected_action_counts": selections,
                    "num_observations": cell.observations,
                    "mean_realized_tokens_per_ms": cell.realized_sum / max(1, cell.observations),
                }
                selected += sum(cell.selections.values())
                observed += cell.observations
                realized_sum += cell.realized_sum
                plain += cell.selections.get((0, _CHAIN), 0)
                branched += cell.selections.get((7, _TOP2), 0)
            return {
                "regimes": regimes,
                "num_recommendations": selected,
                "num_observations": observed,
                "mean_realized_tokens_per_ms": realized_sum / max(1, observed),
                "plain_fallback_count": plain,
                "branched_topology_count": branched,
            }
