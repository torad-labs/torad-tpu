"""Host-side routing telemetry and expert placement planning for EP=4 MoE."""

from dataclasses import dataclass
from heapq import heappop, heappush
from operator import index
from threading import Lock
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LayerSkewMetrics:
    """Work on the current contiguous placement, accumulated over observed batches."""

    layer_idx: int
    chip_token_assignments: tuple[int, ...]
    chip_active_tiles: tuple[int, ...]
    straggler_chip: int
    max_over_mean_token_skew: float
    max_over_mean_tile_skew: float
    tile_fill_efficiency: float


@dataclass(frozen=True)
class BalancedPlacementPlanV3:
    """Per-layer placement and its projected mean tile skew across active layers.

    `chip_to_experts[layer, chip, slot]` is the original expert ID for that
    slot. To apply the plan without changing the experts the router selects,
    arrange the weights by this order and remap each routed ID to its flattened
    slot index within the layer. `expert_to_chip` records the destination chip,
    not the slot. Hot candidates are (layer, expert ID, share of layer routes).
    """

    num_layers: int
    num_experts: int
    num_chips: int
    expert_to_chip: np.ndarray
    chip_to_experts: np.ndarray
    before_mean_skew: float
    after_mean_skew: float
    hot_expert_candidates: tuple[tuple[int, int, float], ...]


def _experts_per_chip(num_experts: int, num_chips: int) -> int:
    if num_chips <= 0 or num_experts <= 0 or num_experts % num_chips:
        raise ValueError("num_experts must be a positive multiple of positive num_chips")
    return num_experts // num_chips


def compute_balanced_ep_permutation(
    expert_counts: np.ndarray, *, num_chips: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily place heaviest experts first, with an equal slot budget per chip.

    Equal expert weights retain ascending expert ID order. Each expert goes to
    the lightest chip with an open slot, breaking load ties by chip index. A
    one-dimensional input returns (experts,) and (chips, slots); a 2-D input
    adds a leading layer axis to both.
    """
    counts = np.asarray(expert_counts)
    if counts.ndim not in (1, 2):
        raise ValueError("expert_counts must have shape (experts,) or (layers, experts)")
    num_chips = index(num_chips)
    num_experts = counts.shape[-1]
    slots = _experts_per_chip(num_experts, num_chips)
    if counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("expert_counts must contain finite non-negative numbers")

    rows = np.atleast_2d(counts)
    expert_to_chip = np.empty(rows.shape, dtype=np.intp)
    chip_to_experts = np.empty((rows.shape[0], num_chips, slots), dtype=np.intp)
    for layer_idx, row in enumerate(rows):
        weights = row.tolist()
        chips = [(0, chip, 0) for chip in range(num_chips)]  # load, chip, next slot
        for expert in sorted(range(num_experts), key=weights.__getitem__, reverse=True):
            load, chip, slot = heappop(chips)
            expert_to_chip[layer_idx, expert] = chip
            chip_to_experts[layer_idx, chip, slot] = expert
            if slot + 1 < slots:
                heappush(chips, (load + weights[expert], chip, slot + 1))

    if counts.ndim == 1:
        return expert_to_chip[0], chip_to_experts[0]
    return expert_to_chip, chip_to_experts


def _skew(chip_counts: tuple[int, ...], total: int) -> float:
    return max(chip_counts) * len(chip_counts) / total if total else 1.0


class EP4ExpertLoadAnalyzerV3:
    """Observe one EP routing invocation at a time and plan from measured tile work.

    Reported skew is a ratio of accumulated counts, not a latency measurement
    or an average of per-batch peaks. Set `tile_m` to the measured workload's
    tile height; separate invocations cannot share a partially filled tile.
    """

    def __init__(
        self,
        *,
        num_layers: int = 48,
        num_experts: int = 384,
        num_chips: int = 4,
        tile_m: int = 8,
    ) -> None:
        self.num_layers = index(num_layers)
        self.num_experts = index(num_experts)
        self.num_chips = index(num_chips)
        self.tile_m = index(tile_m)
        self._slots = _experts_per_chip(self.num_experts, self.num_chips)
        if self.num_layers <= 0 or self.tile_m <= 0:
            raise ValueError("num_layers and tile_m must be positive")

        self._lock = Lock()
        shape = (self.num_layers, self.num_experts)
        self._expert_tokens = np.zeros(shape, dtype=np.int64)
        self._expert_tiles = np.zeros(shape, dtype=np.int64)
        self._observed_batches = 0

    def _check_layer(self, layer_idx: int) -> int:
        layer_idx = index(layer_idx)
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx out of range: {layer_idx}")
        return layer_idx

    def observe_routing_batch(self, layer_idx: int, topk_expert_ids: np.ndarray) -> None:
        """Count every routed assignment; negative expert IDs denote padding."""
        layer_idx = self._check_layer(layer_idx)
        ids = np.asarray(topk_expert_ids).ravel()
        if ids.dtype.kind not in "iu":
            raise TypeError("topk_expert_ids must contain integer IDs")
        if np.any(ids >= self.num_experts):
            raise ValueError(f"expert ID out of range for {self.num_experts} experts")

        valid_ids = ids[ids >= 0].astype(np.intp, copy=False)
        tokens = np.bincount(valid_ids, minlength=self.num_experts)
        tiles = (tokens - 1) // self.tile_m + 1
        with self._lock:
            self._expert_tokens[layer_idx] += tokens
            self._expert_tiles[layer_idx] += tiles
            self._observed_batches += 1

    def layer_report(self, layer_idx: int) -> LayerSkewMetrics:
        """Summarize the current placement; empty work has neutral skew (1.0)."""
        layer_idx = self._check_layer(layer_idx)
        shape = (self.num_chips, self._slots)
        with self._lock:
            tokens = tuple(self._expert_tokens[layer_idx].reshape(shape).sum(axis=1).tolist())
            tiles = tuple(self._expert_tiles[layer_idx].reshape(shape).sum(axis=1).tolist())
        total_tokens = sum(tokens)
        total_tiles = sum(tiles)
        return LayerSkewMetrics(
            layer_idx=layer_idx,
            chip_token_assignments=tokens,
            chip_active_tiles=tiles,
            straggler_chip=tiles.index(max(tiles)),
            max_over_mean_token_skew=_skew(tokens, total_tokens),
            max_over_mean_tile_skew=_skew(tiles, total_tiles),
            tile_fill_efficiency=total_tokens / (total_tiles * self.tile_m) if total_tiles else 0.0,
        )

    def build_rebalance_plan(self, *, top_hot_per_layer: int = 2) -> BalancedPlacementPlanV3:
        """Propose a tile-weighted LPT placement without changing the current one."""
        top_hot_per_layer = index(top_hot_per_layer)
        if top_hot_per_layer < 0:
            raise ValueError("top_hot_per_layer must be non-negative")
        with self._lock:
            tokens = self._expert_tokens.copy()
            tiles = self._expert_tiles.copy()

        expert_to_chip, chip_to_experts = compute_balanced_ep_permutation(
            tiles, num_chips=self.num_chips
        )
        layer_ids = np.arange(self.num_layers)[:, None, None]
        before = tiles.reshape(chip_to_experts.shape).sum(axis=-1)
        after = tiles[layer_ids, chip_to_experts].sum(axis=-1)
        totals = tiles.sum(axis=1)
        active = totals > 0
        before_mean_skew = after_mean_skew = 1.0
        if np.any(active):
            before_mean_skew = float(np.mean(before.max(axis=1)[active] / totals[active]) * self.num_chips)
            after_mean_skew = float(np.mean(after.max(axis=1)[active] / totals[active]) * self.num_chips)

        hot = []
        if top_hot_per_layer:
            for layer_idx in np.flatnonzero(active).tolist():
                counts = tokens[layer_idx].tolist()
                total = sum(counts)
                hottest = sorted(range(self.num_experts), key=counts.__getitem__, reverse=True)
                for expert in hottest[:top_hot_per_layer]:
                    if counts[expert] == 0:
                        break
                    hot.append((layer_idx, expert, counts[expert] / total))

        expert_to_chip.setflags(write=False)
        chip_to_experts.setflags(write=False)
        return BalancedPlacementPlanV3(
            num_layers=self.num_layers,
            num_experts=self.num_experts,
            num_chips=self.num_chips,
            expert_to_chip=expert_to_chip,
            chip_to_experts=chip_to_experts,
            before_mean_skew=before_mean_skew,
            after_mean_skew=after_mean_skew,
            hot_expert_candidates=tuple(hot),
        )

    def reset(self) -> None:
        """Clear every layer's counters atomically."""
        with self._lock:
            self._expert_tokens.fill(0)
            self._expert_tiles.fill(0)
            self._observed_batches = 0

    def stats(self) -> dict[str, Any]:
        """Return a consistent snapshot of the tracker configuration and totals."""
        with self._lock:
            return {
                "num_layers": self.num_layers,
                "num_experts": self.num_experts,
                "num_chips": self.num_chips,
                "tile_m": self.tile_m,
                "observed_batches": self._observed_batches,
                "total_token_assignments": int(self._expert_tokens.sum()),
                "total_active_tiles": int(self._expert_tiles.sum()),
            }
