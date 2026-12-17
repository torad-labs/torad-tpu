# cython: annotation_typing=False
"""Bounded, text-free diagnostic telemetry for Inkling serving.

Record only schema-owned counters and enums; unknown names and arbitrary string
values are never retained. Correlation hashes are pseudonyms, not anonymization.
Disabling hashing drops identifiers. The CRC detects corruption, not forgery.
"""

from __future__ import annotations

import json
import time
import zlib
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from threading import Lock
from typing import Any, Literal, Optional


_IDENTIFIERS = frozenset({"session_id", "tenant_id", "request_id"})
_FORBIDDEN = frozenset({
    "prompt", "messages", "content", "text", "completion", "reasoning", "api_key", "authorization",
})
_ENUMS = {
    "action": frozenset({"admit", "evict", "park", "preempt", "resume", "trim", "overrun_trim", "drain"}),
    "reason": frozenset({"capacity", "expired", "hbm_pressure", "overrun", "spot", "slo"}),
    "signal": frozenset({"maintenance", "preemption", "preempted", "drain", "shutdown"}),
    "finish_reason": frozenset({"stop", "length", "tool_calls", "cancelled", "error"}),
}
_COMMON = _IDENTIFIERS | {"duration_ms", "pending_requests"}
# Only numeric fields from a completed, isolated stream may accompany its correlation tag.
SCHEDULER_PHASE_MS = ("queued_ms", "prefilling_ms", "decoding_ms", "paused_ms", "parked_ms")
STREAM_DETAIL_FIELDS = (
    *SCHEDULER_PHASE_MS, "ttft_ms", "max_itl_ms", "device_prefilled_tokens", "cached_tokens",
)
# Per-kind schemas also cap retained entry size, even if kwargs are user-controlled.
_EVENT_FIELDS = {
    "request_admit": _COMMON | {"prompt_tokens", "cached_tokens", "batch_size", "reason"},
    "prefill_chunk": _COMMON | {"tokens", "cached_tokens", "cold", "batch_size"},
    "decode_step": _COMMON | {"itl_ms", "max_itl_ms", "speculative_enabled", "drafted_tokens", "accepted_tokens"},
    "request_done": _COMMON | {
        *STREAM_DETAIL_FIELDS, "tpot_ms", "completion_tokens", "finish_reason", "temperature", "top_p",
    },
    "cache_match": _COMMON | {"matched_tokens", "cached_pages", "hits", "first_diverging_page"},
    "cache_evict": _COMMON | {"evicted_pages", "parked_evictions", "reason"},
    "live_preempt": _COMMON | {"hbm_free_pages", "hbm_total_pages", "reason"},
    "compaction_guard": _COMMON | {"overrun_trim", "trimmed_messages", "trimmed_tokens", "action", "reason"},
    "spot_signal": _COMMON | {"signal", "action", "drain_ms"},
    "slo_breach": _COMMON | {"max_itl_ms", "ttft_ms", "tpot_ms", "reason"},
}
_EXTRA_CONTAINERS = frozenset({
    "prefix_cache", "slo", "scheduler", "hbm", "nested", "radix_subpage",
    "max_itl_ms", "ttft_ms", "tpot_ms", "cached_ttft_ms", "cold_ttft_ms", "goodput",
})
_EXTRA_FIELDS = _EXTRA_CONTAINERS | frozenset().union(*_EVENT_FIELDS.values()) | {
    "count", "min", "max", "mean", "p50", "p95", "p99", "window_s", "span_s", "now", "sample_count",
    "hits", "misses", "hit_rate", "pinned_pages", "evictable_pages", "evictions", "cached_snapshots",
    "snapshot_bytes", "deduped_inserts", "parked_turns", "parked_tail_bytes", "parked_hits",
    "page0_misses", "last_first_diverging_page",
    "good_ratio", "good_requests", "total_requests", "tokens_per_sec", "good_completion_tokens",
    "jains_fairness_index", "dspark_accepted_tokens", "pld_accepted_tokens", "preemption_count",
}
_SKIP = object()
_HASH_ID = object()
_FIELD_RULES = {key: _HASH_ID if key in _IDENTIFIERS else _ENUMS.get(key) for key in _EXTRA_FIELDS}
_EVENT_SCHEMAS = {kind: (kind, {key: (key, _FIELD_RULES[key]) for key in keys}) for kind, keys in _EVENT_FIELDS.items()}
_BUNDLE_FIELDS = frozenset({"version", "created_at_monotonic", "stats", "anomalies", "events", "extra_metrics"})


def sanitize_Correlation_id(value: str, hash_identifiers: bool = True) -> str:
    """Return a fixed-width SHA-256 prefix, or no tag when hashing is off."""
    if hash_identifiers and type(value) is str and value:
        return sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return ""


def _safe_scalar(rule: Any, value: Any, hash_identifiers: bool) -> Any:
    value_type = type(value)
    if rule is None:
        if value_type is float:
            return value if isfinite(value) else _SKIP
        if value_type is bool or (value_type is int and value.bit_length() < 64):
            return value
    elif rule is _HASH_ID:
        return sanitize_Correlation_id(value, hash_identifiers) or _SKIP
    elif value_type is str and value in rule:
        return value
    return _SKIP


def _is_forbidden(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in _FORBIDDEN


def _scrub_extra_metrics(
    value: Any, hash_identifiers: bool, *, allowed: bool = True, depth: int = 0
) -> tuple[Any, int]:
    # Extra metrics are a bounded-depth diagnostic tree, not arbitrary JSON.
    # Traverse rejected subtrees too so denied keys still count as attempts.
    if depth == 32:
        return _SKIP, 0
    redacted = 0
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            named = type(key) is str
            forbidden = named and _is_forbidden(key)
            redacted += int(forbidden)
            keep = allowed and named and key in _EXTRA_FIELDS and not forbidden
            if isinstance(item, Mapping) or type(item) in (list, tuple):
                result, attempts = _scrub_extra_metrics(
                    item, hash_identifiers, allowed=keep and key in _EXTRA_CONTAINERS, depth=depth + 1,
                )
                redacted += attempts
            else:
                result = _safe_scalar(_FIELD_RULES[key], item, hash_identifiers) if keep else _SKIP
            if result is not _SKIP:
                clean[key] = result
        return (clean if allowed else _SKIP), redacted
    if type(value) in (list, tuple):
        items = []
        for item in value:
            result, attempts = _scrub_extra_metrics(item, hash_identifiers, allowed=allowed, depth=depth + 1)
            redacted += attempts
            if result is not _SKIP:
                items.append(result)
        return (items if allowed else _SKIP), redacted
    return _SKIP, 0


@dataclass(frozen=True, slots=True)
class FlightEvent:
    seq: int
    ts_monotonic: float
    kind: str
    corr_id: str
    metrics: dict[str, float | int | str | bool]


# A compact row avoids frozen attribute assignments on every record; FlightEvent
# defines the public projection. The row owns its metrics and never mutates them.
_EventRow = tuple[int, float, str, str, dict[str, float | int | str | bool]]


@dataclass(frozen=True)
class AnomalyFinding:
    code: str
    severity: Literal["warning", "critical"]
    summary: str
    evidence: dict[str, float | int]
    recommended_action: str


def _nonnegative(value: Any) -> float | int:
    if type(value) is int and 0 <= value < 1 << 63:
        return value
    if type(value) is float and isfinite(value) and value >= 0:
        return value
    return 0


def _find_anomalies(
    events: tuple[_EventRow, ...],
    now: float,
    itl_slo_ms: float,
    *,
    window_s: float = 120.0,
    prefix_cache_stats: Optional[Mapping[str, Any]] = None,
    slo_snapshot: Optional[Mapping[str, Any]] = None,
    hbm_free_pages: Optional[int] = None,
    hbm_total_pages: Optional[int] = None,
) -> list[AnomalyFinding]:
    cutoff = now - window_s
    matches = evicts = cold_chunks = preempts = trims = draft_steps = 0
    max_itl: float | int = 0
    pending: float | int = 0
    accepted: float | int = 0
    for _, ts, kind, _, metrics in reversed(events):
        if ts < cutoff:
            break
        pending = max(pending, _nonnegative(metrics.get("pending_requests")))
        if kind == "cache_match":
            matches += 1
        elif kind == "cache_evict":
            evicts += 1
        elif kind == "prefill_chunk":
            tokens = _nonnegative(metrics.get("tokens"))
            cold = metrics.get("cold", not _nonnegative(metrics.get("cached_tokens")))
            cold_chunks += int(cold is True and tokens >= 1024)
        elif kind == "decode_step":
            max_itl = max(max_itl, _nonnegative(metrics.get("itl_ms")), _nonnegative(metrics.get("max_itl_ms")))
            step = metrics.get("accepted_tokens")
            if (metrics.get("speculative_enabled") is True
                    and (type(step) is int or type(step) is float) and step >= 0):
                draft_steps += 1
                accepted += step
        elif kind == "request_done":
            max_itl = max(max_itl, _nonnegative(metrics.get("max_itl_ms")))
        elif kind == "live_preempt":
            preempts += 1
        elif kind == "compaction_guard":
            trims += int(metrics.get("overrun_trim", (
                metrics.get("action") == "overrun_trim" or _nonnegative(metrics.get("trimmed_messages")) > 0
            )) is True)

    cache = prefix_cache_stats or {}
    parked_evictions = _nonnegative(cache.get("parked_evictions"))
    parked_hits = _nonnegative(cache.get("parked_hits"))
    eviction_ratio = evicts / max(1, matches + evicts)
    parked_ratio = parked_evictions / max(1, parked_hits + parked_evictions)
    findings = []
    if (evicts >= 20 and eviction_ratio >= 0.70) or (parked_evictions >= 20 and parked_ratio > 0.80):
        findings.append(AnomalyFinding(
            "CACHE_THRASH_STORM", "critical", "Cache evictions are crowding out cache hits.",
            {"cache_evicts": evicts, "cache_matches": matches, "eviction_ratio": eviction_ratio,
             "parked_evictions": parked_evictions, "parked_hits": parked_hits, "parked_eviction_ratio": parked_ratio},
            "Inspect eviction decisions and parked-turn residency before changing cache capacity.",
        ))

    slo = slo_snapshot or {}
    snapshot_time = slo.get("now")
    if snapshot_time is None or (type(snapshot_time) in (int, float) and cutoff <= snapshot_time <= now):
        snapshot_itl = slo.get("max_itl_ms")
        if isinstance(snapshot_itl, Mapping):
            snapshot_itl = snapshot_itl.get("max")
        max_itl = max(max_itl, _nonnegative(snapshot_itl))
        pending = max(pending, _nonnegative(slo.get("pending_requests")))
    if max_itl > 2 * itl_slo_ms and (cold_chunks or pending >= 4):
        findings.append(AnomalyFinding(
            "PREFILL_DECODE_STARVATION", "critical", "Decode stalls coincide with cold prefill or queue pressure.",
            {"max_itl_ms": max_itl, "itl_slo_ms": itl_slo_ms, "cold_prefill_chunks": cold_chunks,
             "pending_requests": pending},
            "Inspect prefill chunk sizes and whether queued prefill is crowding out decode scheduling.",
        ))

    if draft_steps >= 30 and accepted / draft_steps < 1.35:
        findings.append(AnomalyFinding(
            "SPECULATIVE_ACCEPTANCE_COLLAPSE", "warning", "Speculative drafting is accepting few tokens.",
            {"speculative_steps": draft_steps, "accepted_tokens_per_step": accepted / draft_steps},
            "Compare drafting modes and verify that draft and target inputs still match.",
        ))

    hbm_evidence: dict[str, float | int] = {"live_preempts": preempts}
    low_pages = False
    if type(hbm_total_pages) is int and hbm_total_pages > 0 and type(hbm_free_pages) is int and hbm_free_pages >= 0:
        free_ratio = hbm_free_pages / hbm_total_pages
        low_pages = free_ratio < 0.05
        hbm_evidence.update(hbm_free_pages=hbm_free_pages, hbm_total_pages=hbm_total_pages, hbm_free_ratio=free_ratio)
    if low_pages or preempts >= 3:
        findings.append(AnomalyFinding(
            "HBM_PAGE_EXHAUSTION_RISK", "critical" if low_pages else "warning",
            "KV page headroom is low or live requests are repeatedly preempted.", hbm_evidence,
            "Check page headroom and reclaim timing before admitting more long-context work.",
        ))

    if trims >= 3:
        findings.append(AnomalyFinding(
            "COMPACTION_TRIM_SURGE", "warning", "Compaction repeatedly trimmed context after an overrun.",
            {"overrun_trims": trims}, "Check the compaction trigger and reserved context headroom.",
        ))
    return findings


class ServingFlightRecorderV3:
    """Thread-safe ring with rolling counts for retained events and a lifetime sequence."""

    def __init__(
        self,
        max_events: int = 4096,
        hash_identifiers: bool = True,
        itl_slo_ms: float = 250.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        self._events: deque[_EventRow] = deque(maxlen=max_events)
        self._max_events = max_events
        self._hash_identifiers = hash_identifiers
        self._itl_slo_ms = itl_slo_ms
        self._clock = clock
        self._lock = Lock()
        self._total = 0
        self._redacted = 0
        self._counts = dict.fromkeys(_EVENT_SCHEMAS, 0)

    def record(self, kind: str, corr_id: str = "", **metrics: Any) -> int:
        schema = _EVENT_SCHEMAS.get(kind) if type(kind) is str else None
        if schema is None:
            raise ValueError("unknown flight event kind")
        kind, fields = schema
        redacted = 0
        clean = {}
        hashing = self._hash_identifiers
        for key, value in metrics.items():
            if type(key) is not str:
                continue
            field = fields.get(key)
            if field is not None:
                name, rule = field
                result = _safe_scalar(rule, value, hashing)
                if result is not _SKIP:
                    clean[name] = result
            elif _is_forbidden(key):
                redacted += 1
        tag = sanitize_Correlation_id(corr_id, hashing) if corr_id else ""
        with self._lock:
            seq = self._total + 1
            event = (seq, self._clock(), kind, tag, clean)
            events = self._events
            evicted_kind = events[0][2] if len(events) == self._max_events else None
            if evicted_kind != kind:
                self._counts[kind] += 1
                if evicted_kind is not None:
                    self._counts[evicted_kind] -= 1
            events.append(event)
            self._total = seq
            if redacted:
                self._redacted += redacted
        return seq

    def recent_events(self, *, limit: int = 200, kind: Optional[str] = None, since_seq: int = 0) -> list[dict[str, Any]]:
        """Return the newest matches in sequence order; since_seq is exclusive."""
        if limit <= 0:
            return []
        tail = []
        with self._lock:
            for event in reversed(self._events):
                if event[0] <= since_seq:
                    break
                if kind is None or event[2] == kind:
                    tail.append(event)
                    if len(tail) == limit:
                        break
        return [_event_dict(event) for event in reversed(tail)]

    def detect_anomalies(
        self,
        *,
        window_s: float = 120.0,
        prefix_cache_stats: Optional[Mapping[str, Any]] = None,
        slo_snapshot: Optional[Mapping[str, Any]] = None,
        hbm_free_pages: Optional[int] = None,
        hbm_total_pages: Optional[int] = None,
    ) -> list[AnomalyFinding]:
        """Check retained events and optional aggregate snapshots, without blocking writers during scanning."""
        with self._lock:
            now, events = self._clock(), tuple(self._events)
        return _find_anomalies(
            events, now, self._itl_slo_ms, window_s=window_s, prefix_cache_stats=prefix_cache_stats,
            slo_snapshot=slo_snapshot, hbm_free_pages=hbm_free_pages, hbm_total_pages=hbm_total_pages,
        )

    def export_incident_bundle(
        self, *, tail_events: int = 512, extra_metrics: Optional[Mapping[str, Any]] = None, **anomaly_kwargs: Any,
    ) -> bytes:
        extras, redacted = _scrub_extra_metrics(extra_metrics if extra_metrics is not None else {}, self._hash_identifiers)
        with self._lock:
            now, events = self._clock(), tuple(self._events)
            self._redacted += redacted
            stats = self._stats_locked()
        findings = _find_anomalies(events, now, self._itl_slo_ms, **anomaly_kwargs)
        payload = {
            "version": 1,
            "created_at_monotonic": now,
            "stats": stats,
            "anomalies": [asdict(finding) for finding in findings],
            "events": [_event_dict(event) for event in events[-tail_events:]] if tail_events > 0 else [],
            "extra_metrics": extras,
        }
        payload["crc32_hex"] = _checksum(payload)
        return _canonical_json(payload)

    def _stats_locked(self) -> dict[str, Any]:
        return {
            "total_recorded": self._total,
            "buffered_events": len(self._events),
            "max_events": self._max_events,
            "counts_by_kind": {kind: count for kind, count in self._counts.items() if count},
            "redacted_field_attempts": self._redacted,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats_locked()


def _event_dict(row: _EventRow) -> dict[str, Any]:
    event = FlightEvent(*row)
    return {
        "seq": event.seq, "ts_monotonic": event.ts_monotonic, "kind": event.kind,
        "corr_id": event.corr_id, "metrics": event.metrics.copy(),
    }


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _checksum(payload: dict[str, Any]) -> str:
    return f"{zlib.crc32(_canonical_json(payload)):08x}"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate incident bundle key")
        result[key] = value
    return result


def verify_and_load_incident_bundle(raw: bytes) -> dict[str, Any]:
    """Load a version-1 UTF-8 bundle only after validating its canonical CRC32."""
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(payload, dict):
            raise ValueError
        crc = payload.pop("crc32_hex", None)
        if payload.keys() != _BUNDLE_FIELDS or type(payload["version"]) is not int or payload["version"] != 1:
            raise ValueError
        expected = _checksum(payload)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid incident bundle") from exc
    if crc != expected:
        raise ValueError("incident bundle CRC32 mismatch")
    payload["crc32_hex"] = crc
    return payload


__all__ = ["AnomalyFinding", "FlightEvent", "ServingFlightRecorderV3", "sanitize_Correlation_id",
           "verify_and_load_incident_bundle"]
