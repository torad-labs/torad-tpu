# cython: annotation_typing=False
"""Prioritize XLA warmup from traffic and reuse compatible compiled shapes."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
from sys import float_info
from tempfile import NamedTemporaryFile
from threading import RLock
import time
from typing import Any

from models.inkling2_small.serving.warmup_planner import (
    DecodeShape,
    PrefillShape,
    TieredWarmupPlan,
    WarmupTier,
)


_Shape = PrefillShape | DecodeShape
_REQUIRED_PREFILL = PrefillShape(1, 256, "last")
_REQUIRED_DECODE = DecodeShape(1, "full_vocab", plain=True)
_DEFAULT_PREFILL_COMPILE_MS = 12_000.0
_DEFAULT_DECODE_COMPILE_MS = 8_000.0
_MAX_HITS = 1e15


@dataclass(frozen=True)
class ShapeCompileSpec:
    """The executable shape and its page/flag specialization."""

    shape: _Shape
    page_bucket: int = 0
    flags: str = ""

    def __post_init__(self) -> None:
        _check_shape(self.shape)
        bucket = index(self.page_bucket)
        if bucket < 0:
            raise ValueError("page_bucket must be non-negative")
        if not isinstance(self.flags, str):
            raise TypeError("flags must be text")
        object.__setattr__(self, "page_bucket", bucket)


@dataclass(frozen=True)
class ShapeCompileTelemetry:
    shape: PrefillShape | DecodeShape
    hit_count: float
    estimated_compile_ms: float
    compiled: bool
    last_seen_ts: float


@dataclass(frozen=True)
class ColdCompileShieldDecision:
    action: str
    target_shape: PrefillShape | DecodeShape | ShapeCompileSpec
    avoided_compile_stall: bool
    padding_overhead_ratio: float
    reason: str


@dataclass
class _TrackedShape:
    hits: float = 0.0
    compile_ms: float | None = None
    last_seen_ts: float = 0.0
    compiled: bool = False
    observed: bool = False
    history: ShapeCompileTelemetry | None = None


def _check_shape(shape: _Shape) -> None:
    if not isinstance(shape, (PrefillShape, DecodeShape)):
        raise TypeError("shape must be PrefillShape or DecodeShape")
    if index(shape.batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if isinstance(shape, PrefillShape):
        if index(shape.q_len) <= 0:
            raise ValueError("q_len must be positive")
        mode = shape.logits_mode
    else:
        if not isinstance(shape.shared_prefix, bool) or not isinstance(shape.plain, bool):
            raise TypeError("decode shape flags must be boolean")
        mode = shape.stochastic_mode
    if not isinstance(mode, str) or not mode:
        raise ValueError("shape mode must be a non-empty string")


def _shape_key(shape: _Shape) -> tuple[Any, ...]:
    if isinstance(shape, PrefillShape):
        return ("prefill", shape.batch_size, shape.q_len, shape.logits_mode)
    return ("decode", shape.batch_size, shape.stochastic_mode, shape.shared_prefix, shape.plain)


def _compile_spec(shape: _Shape | ShapeCompileSpec, page_bucket: int, flags: str) -> ShapeCompileSpec:
    if isinstance(shape, ShapeCompileSpec):
        if page_bucket != 0 or flags != "":
            raise ValueError("supply page_bucket and flags on the spec or as arguments, not both")
        return shape
    return ShapeCompileSpec(shape, page_bucket, flags)


def _spec_key(spec: ShapeCompileSpec) -> tuple[Any, ...]:
    return (*_shape_key(spec.shape), spec.page_bucket, spec.flags)


def _encode_shape(spec: ShapeCompileSpec) -> dict[str, Any]:
    shape = spec.shape
    if isinstance(shape, PrefillShape):
        payload = {"kind": "prefill", "batch_size": index(shape.batch_size), "q_len": index(shape.q_len),
                   "logits_mode": shape.logits_mode}
    else:
        payload = {"kind": "decode", "batch_size": index(shape.batch_size), "stochastic_mode": shape.stochastic_mode,
                   "shared_prefix": shape.shared_prefix, "plain": shape.plain}
    if spec.page_bucket:
        payload["page_bucket"] = spec.page_bucket
    if spec.flags:
        payload["flags"] = spec.flags
    return payload


def _decode_shape(fields: dict[str, Any]) -> ShapeCompileSpec:
    payload = dict(fields)
    kind = payload.pop("kind")
    page_bucket, flags = payload.pop("page_bucket", 0), payload.pop("flags", "")
    if kind == "prefill":
        shape = PrefillShape(**payload)
    elif kind == "decode":
        shape = DecodeShape(**payload)
    else:
        raise ValueError(f"unknown shape kind: {kind!r}")
    return ShapeCompileSpec(shape, page_bucket, flags)


def _nonnegative_finite(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and non-negative") from exc
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _stall_value(telemetry: ShapeCompileTelemetry) -> float:
    return min(telemetry.hit_count * telemetry.estimated_compile_ms, float_info.max)


def _to_tier(shapes: list[_Shape], slot_page_helpers: bool) -> WarmupTier:
    return WarmupTier(
        tuple(s for s in shapes if isinstance(s, PrefillShape)),
        tuple(s for s in shapes if isinstance(s, DecodeShape)),
        slot_page_helpers,
    )


def _compatible_bucket_rank(
    requested: _Shape, compiled: _Shape
) -> tuple[int, bool] | None:
    if isinstance(requested, PrefillShape) and isinstance(compiled, PrefillShape):
        same_mode = compiled.logits_mode == requested.logits_mode
        if (
            compiled.batch_size == requested.batch_size
            and compiled.q_len >= requested.q_len
            and (same_mode or (requested.logits_mode == "none" and compiled.logits_mode == "last"))
        ):
            # When Q ties, don't produce logits the caller would discard.
            return compiled.q_len, not same_mode
    elif isinstance(requested, DecodeShape) and isinstance(compiled, DecodeShape):
        if (
            compiled.batch_size >= requested.batch_size
            and compiled.stochastic_mode == requested.stochastic_mode
            and compiled.shared_prefix == requested.shared_prefix
            and compiled.plain == requested.plain
        ):
            return compiled.batch_size, False
    return None


class TrafficDrivenWarmupPrioritizerV3:
    """Track traffic history separately from executable residency in this process."""

    def __init__(self, *, max_tracked_shapes: int = 256) -> None:
        self._capacity = index(max_tracked_shapes)
        if self._capacity < 1:
            raise ValueError("max_tracked_shapes must be positive")
        self._lock = RLock()
        self._tracked: OrderedDict[ShapeCompileSpec, _TrackedShape] = OrderedDict()
        self._cold_compiles = 0
        self._stalls_avoided = 0

    def _live_entry(self, spec: ShapeCompileSpec) -> _TrackedShape:
        entry = self._tracked.get(spec)
        if entry is None:
            if len(self._tracked) == self._capacity:
                self._tracked.popitem(last=False)
            entry = self._tracked[spec] = _TrackedShape()
        self._tracked.move_to_end(spec)
        entry.observed = True
        return entry

    def record_shape_hit(
        self, shape: _Shape | ShapeCompileSpec, *, weight: float = 1.0, now: float | None = None,
        page_bucket: int = 0, flags: str = "",
    ) -> None:
        spec = _compile_spec(shape, page_bucket, flags)
        weight = _nonnegative_finite(weight, "weight")
        ts = time.time() if now is None else _nonnegative_finite(now, "now")
        with self._lock:
            entry = self._live_entry(spec)
            entry.hits = min(_MAX_HITS, entry.hits + weight)
            entry.last_seen_ts = max(entry.last_seen_ts, ts)

    def mark_compiled(
        self, shape: _Shape | ShapeCompileSpec, *, compile_ms: float | None = None,
        page_bucket: int = 0, flags: str = "",
    ) -> None:
        """Register a usable executable in the caller's current compile context."""
        spec = _compile_spec(shape, page_bucket, flags)
        if compile_ms is not None:
            compile_ms = _nonnegative_finite(compile_ms, "compile_ms")
        with self._lock:
            entry = self._live_entry(spec)
            if compile_ms is not None:
                entry.compile_ms = compile_ms
            entry.compiled = True

    def is_compiled(self, shape: _Shape | ShapeCompileSpec, *, page_bucket: int = 0, flags: str = "") -> bool:
        spec = _compile_spec(shape, page_bucket, flags)
        with self._lock:
            entry = self._tracked.get(spec)
            return entry is not None and entry.compiled

    def _telemetry(self, spec: ShapeCompileSpec) -> ShapeCompileTelemetry:
        entry = self._tracked.get(spec)
        historical = entry.history if entry is not None else None
        if entry is not None and entry.compile_ms is not None:
            estimate = entry.compile_ms
        elif historical is not None:
            estimate = historical.estimated_compile_ms
        else:
            estimate = _DEFAULT_PREFILL_COMPILE_MS if isinstance(spec.shape, PrefillShape) else _DEFAULT_DECODE_COMPILE_MS
        return ShapeCompileTelemetry(
            spec.shape,
            min(_MAX_HITS, (entry.hits if entry is not None else 0.0)
                + (historical.hit_count if historical is not None else 0.0)),
            estimate,
            entry is not None and entry.compiled,
            max(entry.last_seen_ts if entry is not None else 0.0,
                historical.last_seen_ts if historical is not None else 0.0),
        )

    def reprioritize_warmup_plan(
        self, base_plan: TieredWarmupPlan, *, essential_budget_ms: float = 45_000.0
    ) -> TieredWarmupPlan:
        """Pack the essential budget globally; preserve descending rank within each shape family.

        Mandatory baseline shapes can exceed the budget by themselves. Equal
        scores keep the base plan's order, then a stable order for observed-only
        shapes. The base type exposes prefill and decode as separate sequences.
        """
        budget = float(essential_budget_ms)
        if not budget >= 0:
            raise ValueError("essential_budget_ms must be non-negative")
        essential, secondary = base_plan.essential, base_plan.secondary
        prefill = essential.prefill + secondary.prefill
        decode = essential.decode + secondary.decode
        max_prefill_batch = max((s.batch_size for s in prefill), default=0)
        max_query = max((s.q_len for s in prefill), default=0)
        max_decode_batch = max((s.batch_size for s in decode), default=0)

        with self._lock:
            candidates = {shape: self._telemetry(ShapeCompileSpec(shape)) for shape in dict.fromkeys(prefill + decode)}
            # The legacy plan has no page or flag fields. Keep specialized
            # observations for runtime decisions, not this default plan.
            observed = sorted(
                (spec.shape for spec in self._tracked if not spec.page_bucket and not spec.flags
                 and spec.shape not in candidates),
                key=_shape_key,
            )
            for shape in observed:
                if isinstance(shape, PrefillShape):
                    in_envelope = shape.batch_size <= max_prefill_batch and shape.q_len <= max_query
                else:
                    in_envelope = shape.batch_size <= max_decode_batch
                if in_envelope:
                    telemetry = self._telemetry(ShapeCompileSpec(shape))
                    if telemetry.hit_count > 0:
                        candidates[shape] = telemetry

        required: list[_Shape] = []
        if _REQUIRED_PREFILL in essential.prefill:
            required.append(_REQUIRED_PREFILL)
        elif essential.prefill:
            required.append(essential.prefill[0])
        if _REQUIRED_DECODE in essential.decode:
            required.append(_REQUIRED_DECODE)
        elif essential.decode:
            required.append(essential.decode[0])
        remaining = budget - sum(candidates[shape].estimated_compile_ms for shape in required)
        foreground = list(required)
        background = []
        for telemetry in sorted(candidates.values(), key=_stall_value, reverse=True):
            if telemetry.shape in required:
                continue
            if telemetry.estimated_compile_ms <= remaining:
                foreground.append(telemetry.shape)
                remaining -= telemetry.estimated_compile_ms
            else:
                background.append(telemetry.shape)
        return TieredWarmupPlan(
            _to_tier(foreground, essential.slot_page_helpers),
            _to_tier(background, secondary.slot_page_helpers),
        )

    def resolve_runtime_shape(
        self, requested: _Shape | ShapeCompileSpec, *,
        active_interactive_decodes: int, max_padding_ratio: float = 2.0,
        page_bucket: int = 0, flags: str = "",
    ) -> ColdCompileShieldDecision:
        """Reuse only resident executables with the same page and flag specialization."""
        spec = _compile_spec(requested, page_bucket, flags)
        shape = spec.shape
        if not max_padding_ratio >= 1:
            raise ValueError("max_padding_ratio must be at least 1")
        with self._lock:
            entry = self._tracked.get(spec)
            if entry is not None and entry.compiled:
                self._tracked.move_to_end(spec)
                return ColdCompileShieldDecision("execute_exact", requested, False, 1.0, "exact_shape_compiled")

            if active_interactive_decodes > 0:
                requested_size = shape.q_len if isinstance(shape, PrefillShape) else shape.batch_size
                target = None
                best = None
                for compiled, tracked in self._tracked.items():
                    if not tracked.compiled or (compiled.page_bucket, compiled.flags) != (spec.page_bucket, spec.flags):
                        continue
                    rank = _compatible_bucket_rank(shape, compiled.shape)
                    if rank is None or rank[0] / requested_size > max_padding_ratio:
                        continue
                    if best is None or rank < best:
                        best, target = rank, compiled
                if target is not None and best is not None:
                    self._tracked.move_to_end(target)
                    self._stalls_avoided += 1
                    output = target if isinstance(requested, ShapeCompileSpec) else target.shape
                    return ColdCompileShieldDecision(
                        "pad_to_compiled", output, True, best[0] / requested_size, "compatible_compiled_bucket"
                    )
                reason = "no_compiled_bucket_within_padding_limit"
            else:
                reason = "idle_allows_cold_compile"

            self._cold_compiles += 1
            return ColdCompileShieldDecision("compile_cold", requested, False, 1.0, reason)

    def export_profile(self, *, decay_factor: float = 1.0) -> dict[str, Any]:
        """Return a detached JSON-safe snapshot without changing live counters."""
        decay_factor = _nonnegative_finite(decay_factor, "decay_factor")
        if decay_factor > 1:
            raise ValueError("decay_factor must be at most 1")
        with self._lock:
            snapshot = [(spec, self._telemetry(spec)) for spec in sorted(self._tracked, key=_spec_key)]
        return {
            "version": 1,
            "shapes": [
                {"shape": _encode_shape(spec), "hit_count": item.hit_count * decay_factor,
                 "estimated_compile_ms": item.estimated_compile_ms, "last_seen_ts": item.last_seen_ts}
                for spec, item in snapshot
            ],
        }

    def save_profile(self, path: Path | str, *, decay_factor: float = 0.85) -> None:
        """Atomically persist one decayed snapshot without changing live counters."""
        document = self.export_profile(decay_factor=decay_factor)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as temporary:
            try:
                json.dump(document, temporary, separators=(",", ":"), allow_nan=False)
                temporary.flush()
                os.fsync(temporary.fileno())
                os.replace(temporary.name, target)
            finally:
                Path(temporary.name).unlink(missing_ok=True)

    def load_profile(self, path: Path | str) -> int:
        """Replace historical traffic only; ignore missing or invalid snapshots."""
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(document, dict) or document.get("version") != 1 or not isinstance(document.get("shapes"), list):
                return 0
            loaded = {}
            for row in document["shapes"]:
                spec = _decode_shape(row["shape"])
                if spec in loaded:
                    return 0
                loaded[spec] = ShapeCompileTelemetry(
                    spec.shape,
                    min(_MAX_HITS, _nonnegative_finite(row["hit_count"], "hit_count")),
                    _nonnegative_finite(row["estimated_compile_ms"], "estimated_compile_ms"),
                    False,
                    _nonnegative_finite(row["last_seen_ts"], "last_seen_ts"),
                )
                if len(loaded) > self._capacity:
                    oldest = min(loaded, key=lambda item: (loaded[item].last_seen_ts, _spec_key(item)))
                    del loaded[oldest]
        except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
            return 0

        with self._lock:
            merged = OrderedDict(
                (spec, _TrackedShape(history=loaded[spec]))
                for spec in sorted(loaded, key=lambda item: (loaded[item].last_seen_ts, _spec_key(item)))
            )
            for spec, entry in self._tracked.items():
                if entry.observed:
                    entry.history = loaded.get(spec)
                    merged[spec] = entry
                    merged.move_to_end(spec)
            while len(merged) > self._capacity:
                merged.popitem(last=False)
            self._tracked = merged
            return sum(entry.history is not None for entry in merged.values())

    def stats(self) -> dict[str, Any]:
        """Return detached counters and globally ranked hot shapes."""
        with self._lock:
            counts = {
                "compiled_count": sum(entry.compiled for entry in self._tracked.values()),
                "tracked_count": len(self._tracked),
                "cold_compiles_triggered": self._cold_compiles,
                "cold_stalls_avoided": self._stalls_avoided,
            }
            tracked = [(spec, self._telemetry(spec)) for spec in self._tracked]
        tracked.sort(key=lambda pair: (-_stall_value(pair[1]), _spec_key(pair[0])))
        return {
            **counts,
            "top_hot_shapes": tuple(
                {"shape": _encode_shape(spec), "hit_count": item.hit_count,
                 "estimated_compile_ms": item.estimated_compile_ms, "compiled": item.compiled,
                 "last_seen_ts": item.last_seen_ts, "expected_stall_ms": _stall_value(item)}
                for spec, item in tracked[:10] if item.hit_count > 0
            ),
        }
