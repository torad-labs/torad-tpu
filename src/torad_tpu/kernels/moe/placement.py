"""Host-side routing telemetry and expert placement planning for EP=4 MoE."""

from dataclasses import dataclass
import hashlib
from heapq import heappop, heappush
import json
from operator import index
import os
from pathlib import Path
import tempfile
from threading import Lock
from typing import Any

import numpy as np

IDENTITY_EXPERT_PERMUTATION_SHA256 = "identity"
EXPERT_PERMUTATION_JSON_VERSION = 1
EXPERT_PERMUTATION_ENV_VAR = "TORAD_TPU_EXPERT_PERM_JSON"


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


def validate_expert_permutation(
    perm: Any,
    *,
    num_layers: int | None = None,
    num_experts: int | None = None,
) -> np.ndarray:
    """Validate a `(num_layers, num_experts)` bijective expert permutation `[0..E-1]` per layer."""
    arr = np.asarray(perm)
    if arr.ndim != 2:
        raise ValueError(f"expert_permutation must be 2-D (layers, experts), got shape {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"expert_permutation must have integer dtype, got {arr.dtype}")
    n_layers, n_experts = int(arr.shape[0]), int(arr.shape[1])
    if n_layers <= 0 or n_experts <= 0:
        raise ValueError(f"expert_permutation dimensions must be positive, got {arr.shape}")
    if num_layers is not None and n_layers != index(num_layers):
        raise ValueError(
            f"expert_permutation num_layers mismatch: got {n_layers}, expected {index(num_layers)}"
        )
    if num_experts is not None and n_experts != index(num_experts):
        raise ValueError(
            f"expert_permutation num_experts mismatch: got {n_experts}, expected {index(num_experts)}"
        )
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= n_experts:
        raise ValueError(
            f"expert_permutation entries must lie in [0..{n_experts - 1}]"
        )
    out = np.ascontiguousarray(arr, dtype=np.int32)
    expected = np.arange(n_experts, dtype=np.int32)
    for layer_idx in range(n_layers):
        row = out[layer_idx]
        if not np.array_equal(np.sort(row), expected):
            raise ValueError(
                f"expert_permutation row {layer_idx} is not a valid bijection of [0..{n_experts - 1}]"
            )
    return out


def is_identity_expert_permutation(perm: Any) -> bool:
    """Return True if `perm` is None or maps every layer to `[0, 1, ..., E - 1]`."""
    if perm is None:
        return True
    arr = validate_expert_permutation(perm)
    expected = np.arange(arr.shape[1], dtype=np.int32)
    return bool(np.all(arr == expected[None, :]))


def compute_expert_permutation_sha256(perm: Any) -> str:
    """Return canonical SHA-256 hex digest for `perm`, or `'identity'` when unpermuted."""
    if perm is None:
        return IDENTITY_EXPERT_PERMUTATION_SHA256
    arr = validate_expert_permutation(perm)
    expected = np.arange(arr.shape[1], dtype=np.int32)
    if bool(np.all(arr == expected[None, :])):
        return IDENTITY_EXPERT_PERMUTATION_SHA256
    h = hashlib.sha256()
    h.update(b"torad-expert-perm-v1:")
    h.update(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(np.ascontiguousarray(arr, dtype="<i4").tobytes())
    return h.hexdigest()


def fit_chip_balanced_expert_permutation(
    routing_counts: np.ndarray,
    num_chips: int = 4,
) -> np.ndarray:
    """Fit a deterministic per-layer greedy chip-balanced expert permutation.

    For each layer of `routing_counts` (`(num_layers, num_experts)` or 1-D `(num_experts,)`):
      - All-zero layers preserve exact identity `np.arange(num_experts, dtype=np.int32)`.
      - Active layers sort experts descending by routing count (breaking ties by ascending
        original expert ID) and greedily place each expert onto the lightest chip with fewer
        than `num_experts // num_chips` experts (breaking load ties by chip index).
      - Experts within each contiguous chip block `[c * slots : (c + 1) * slots]` are sorted
        ascending by original expert ID for deterministic ordering.

    Returns `perm` where `perm[layer, new_e]` is the original expert ID stored at exported
    slot `new_e`.
    """
    counts = np.asarray(routing_counts)
    if counts.ndim not in (1, 2):
        raise ValueError("routing_counts must have shape (experts,) or (layers, experts)")
    num_chips = index(num_chips)
    num_experts = int(counts.shape[-1])
    slots = _experts_per_chip(num_experts, num_chips)
    if counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("routing_counts must contain finite non-negative numbers")

    rows = np.atleast_2d(counts)
    n_layers = int(rows.shape[0])
    perm = np.empty((n_layers, num_experts), dtype=np.int32)
    ident = np.arange(num_experts, dtype=np.int32)

    for layer_idx in range(n_layers):
        row = rows[layer_idx]
        if not np.any(row > 0):
            perm[layer_idx] = ident
            continue
        weights = row.tolist()
        order = sorted(range(num_experts), key=lambda e: (-weights[e], e))
        chips = [(0, chip, 0) for chip in range(num_chips)]  # (accumulated_load, chip, assigned_count)
        buckets: list[list[int]] = [[] for _ in range(num_chips)]
        for expert in order:
            load, chip, assigned = heappop(chips)
            buckets[chip].append(expert)
            if assigned + 1 < slots:
                heappush(chips, (load + weights[expert], chip, assigned + 1))
        for chip in range(num_chips):
            bucket = buckets[chip]
            bucket.sort()
            perm[layer_idx, chip * slots : (chip + 1) * slots] = bucket

    if counts.ndim == 1:
        return perm[0]
    return perm


def compute_chip_load_imbalance(
    routing_counts: np.ndarray,
    perm: np.ndarray | None = None,
    num_chips: int = 4,
) -> dict[str, Any]:
    """Compute per-layer and mean `max_chip_load / mean_chip_load` ratios across contiguous blocks."""
    counts = np.asarray(routing_counts)
    if counts.ndim not in (1, 2):
        raise ValueError("routing_counts must have shape (experts,) or (layers, experts)")
    num_chips = index(num_chips)
    num_experts = int(counts.shape[-1])
    slots = _experts_per_chip(num_experts, num_chips)
    if counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("routing_counts must contain finite non-negative numbers")

    rows = np.atleast_2d(counts).astype(np.float64, copy=False)
    n_layers = int(rows.shape[0])
    if perm is not None:
        perm_arr = np.asarray(perm)
        if counts.ndim == 1 and perm_arr.ndim == 1:
            perm_2d = validate_expert_permutation(
                perm_arr[None, :], num_layers=1, num_experts=num_experts
            )
        else:
            perm_2d = validate_expert_permutation(
                perm_arr, num_layers=n_layers, num_experts=num_experts
            )
        ordered = np.take_along_axis(rows, perm_2d, axis=1)
    else:
        ordered = rows

    chip_loads = ordered.reshape(n_layers, num_chips, slots).sum(axis=2)
    totals = chip_loads.sum(axis=1)
    means = totals / float(num_chips)
    per_layer = np.ones((n_layers,), dtype=np.float64)
    active = means > 0.0
    if np.any(active):
        per_layer[active] = chip_loads.max(axis=1)[active] / means[active]

    active_mean = float(np.mean(per_layer[active])) if np.any(active) else 1.0
    return {
        "per_layer": per_layer,
        "mean": float(np.mean(per_layer)),
        "active_mean": active_mean,
        "max": float(np.max(per_layer)),
        "layers_above_1_10": int(np.sum(per_layer > 1.10)),
        "num_chips": num_chips,
        "chip_loads": chip_loads,
    }


def save_expert_permutation_json(
    path: str | Path,
    perm: np.ndarray,
    *,
    num_chips: int = 4,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Validate and atomically save a `(num_layers, num_experts)` permutation JSON with canonical SHA-256."""
    arr = validate_expert_permutation(perm)
    num_chips = index(num_chips)
    _experts_per_chip(int(arr.shape[1]), num_chips)
    sha = compute_expert_permutation_sha256(arr)
    doc: dict[str, Any] = {
        "version": EXPERT_PERMUTATION_JSON_VERSION,
        "num_layers": int(arr.shape[0]),
        "num_experts": int(arr.shape[1]),
        "num_chips": num_chips,
        "expert_permutation_sha256": sha,
        "permutation": arr.tolist(),
    }
    if metadata is not None:
        doc["metadata"] = dict(metadata)
    dst = Path(path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        tmp.replace(dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return sha


def load_expert_permutation_json(
    path: str | Path,
    *,
    num_layers: int | None = None,
    num_experts: int | None = None,
) -> tuple[np.ndarray, str]:
    """Load, validate bijectivity, verify SHA-256 (if recorded), and return `(perm, sha256)`."""
    src = Path(path).expanduser()
    doc = json.loads(src.read_text(encoding="utf-8"))
    expected_sha: str | None = None
    doc_num_layers: int | None = None
    doc_num_experts: int | None = None
    if isinstance(doc, dict):
        if "permutation" not in doc:
            raise ValueError(f"Expert permutation JSON {src} is missing required 'permutation' key")
        raw_perm = doc["permutation"]
        if "num_layers" in doc and doc["num_layers"] is not None:
            doc_num_layers = int(doc["num_layers"])
        if "num_experts" in doc and doc["num_experts"] is not None:
            doc_num_experts = int(doc["num_experts"])
        if "expert_permutation_sha256" in doc and doc["expert_permutation_sha256"] is not None:
            expected_sha = str(doc["expert_permutation_sha256"]).strip().lower()
    elif isinstance(doc, list):
        raw_perm = doc
    else:
        raise ValueError(f"Unsupported expert permutation JSON payload type: {type(doc).__name__}")

    arr = validate_expert_permutation(raw_perm, num_layers=num_layers, num_experts=num_experts)
    if doc_num_layers is not None and doc_num_layers != int(arr.shape[0]):
        raise ValueError(
            f"Expert permutation JSON {src} header num_layers={doc_num_layers} "
            f"does not match permutation length {arr.shape[0]}"
        )
    if doc_num_experts is not None and doc_num_experts != int(arr.shape[1]):
        raise ValueError(
            f"Expert permutation JSON {src} header num_experts={doc_num_experts} "
            f"does not match permutation width {arr.shape[1]}"
        )
    actual_sha = compute_expert_permutation_sha256(arr)
    if expected_sha is not None and expected_sha != actual_sha:
        raise ValueError(
            f"Expert permutation SHA-256 mismatch in {src}: "
            f"recorded {expected_sha!r}, computed {actual_sha!r}"
        )
    return arr, actual_sha


def resolve_expert_permutation(
    expert_permutation: np.ndarray | str | Path | None = None,
    *,
    num_layers: int,
    num_experts: int,
    env_var: str = EXPERT_PERMUTATION_ENV_VAR,
) -> tuple[np.ndarray | None, str]:
    """Resolve an explicit permutation array/JSON path or `TORAD_TPU_EXPERT_PERM_JSON` env fallback."""
    spec: Any = expert_permutation
    if spec is None and env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            spec = env_val
    if spec is None:
        return None, IDENTITY_EXPERT_PERMUTATION_SHA256
    if isinstance(spec, (str, Path)):
        perm, sha = load_expert_permutation_json(
            spec, num_layers=num_layers, num_experts=num_experts
        )
        return perm, sha
    perm = validate_expert_permutation(spec, num_layers=num_layers, num_experts=num_experts)
    return perm, compute_expert_permutation_sha256(perm)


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

    def export_routing_counts(self, *, use_tiles: bool = False) -> np.ndarray:
        """Return a thread-safe `(num_layers, num_experts)` copy of accumulated routing counts."""
        with self._lock:
            return self._expert_tiles.copy() if use_tiles else self._expert_tokens.copy()

    def fit_balanced_permutation(self, *, use_tiles: bool = False) -> np.ndarray:
        """Fit a per-layer chip-balanced export permutation from observed routing histograms."""
        counts = self.export_routing_counts(use_tiles=use_tiles)
        return fit_chip_balanced_expert_permutation(counts, num_chips=self.num_chips)

    def save_balanced_permutation_json(
        self, path: str | Path, *, use_tiles: bool = False
    ) -> str:
        """Fit a balanced permutation from live routing counts and persist it as JSON."""
        counts = self.export_routing_counts(use_tiles=use_tiles)
        perm = fit_chip_balanced_expert_permutation(counts, num_chips=self.num_chips)
        before = compute_chip_load_imbalance(counts, perm=None, num_chips=self.num_chips)
        after = compute_chip_load_imbalance(counts, perm=perm, num_chips=self.num_chips)
        return save_expert_permutation_json(
            path,
            perm,
            num_chips=self.num_chips,
            metadata={
                "source_metric": "active_tiles" if use_tiles else "token_assignments",
                "before_mean_imbalance": before["mean"],
                "after_mean_imbalance": after["mean"],
                "before_max_imbalance": before["max"],
                "after_max_imbalance": after["max"],
            },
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


MoEExpertLoadTracker = EP4ExpertLoadAnalyzerV3
