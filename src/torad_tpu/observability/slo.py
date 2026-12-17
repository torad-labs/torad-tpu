# cython: annotation_typing=False
"""Rolling SLO telemetry, goodput math, and load generation for the serving fleet.

Three self-contained pieces, all CPU-only and dependency-light (stdlib only; ``httpx`` is imported lazily for the ASGI replay):

1. **`RollingSLORecorderV3`** — thread-safe sliding-window recorder for per-request
   serving telemetry. Tracks exact window quantiles (``p50`` / ``p95`` / ``p99``) for
   TTFT (overall, cached, cold), TPOT and worst per-stream ITL, plus a Goodput SLO
   attainment (a request is *good* when it meets TTFT, TPOT and max-ITL SLOs at
   once), goodput tokens/sec, per-tenant breakdowns, and Jain's fairness index over
   active tenants' windowed token rates. ``snapshot()`` returns a JSON-ready dict;
   ``render_prometheus()`` emits text exposition format.

2. **`DynamicInterleavePacerV3`** — closed-loop controller for the
   prefill/decode interleave inside ``AsyncLiveTPUv3Scheduler``. Static interleave
   ratios stall streaming decodes whenever a prefill chunk fires; this pacer watches
   the P95 of the worst per-stream ITL and stretches or squeezes the prefill budget
   accordingly. Pure function of its inputs — the scheduler decides how and when to call it.

3. **`MultiAgentTraceLoadgenV3`** — deterministic multi-agent tool-use trace generator
   (shared system+tools prefix, growing ``tool_result`` history per turn, tenant IDs
   mixing interactive and background tenants) plus `run_asgi_replay`, an async ASGI
   replay driver that streams SSE from ``/v1/messages`` or ``/v1/chat/completions``,
   measures wall-clock TTFT / TPOT / worst ITL per stream and feeds a
   `RollingSLORecorderV3`.

Thread safety: all mutable state in `RollingSLORecorderV3` is guarded by a single
`threading.Lock`; snapshot and render take the same lock. `DynamicInterleavePacerV3`
is stateless. `MultiAgentTraceLoadgenV3` builds deterministic traces from `seed`.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import asyncio
import json
import math
import random
import threading
import time
from typing import Any, Literal, Mapping, Optional, Sequence

from torad_tpu.observability.prometheus import quote_prometheus_label


# =========================================================================
# Helpers
# =========================================================================

def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Exact quantile of a pre-sorted list via linear interpolation.

    `q` in [0, 1]. Returns 0.0 for an empty input.
    """
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _summary(values: list[float]) -> dict[str, float]:
    if values:
        s = sorted(values)
        return {
            "count": len(values),
            "p50": _quantile(s, 0.50),
            "p95": _quantile(s, 0.95),
            "p99": _quantile(s, 0.99),
            "min": float(s[0]),
            "max": float(s[-1]),
            "mean": sum(values) / len(values),
        }
    return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}


# =========================================================================
# 1. RollingSLORecorderV3
# =========================================================================

class RollingSLORecorderV3:
    """Thread-safe sliding-window serving telemetry with exact quantiles."""

    def __init__(
        self,
        window_s: float = 300.0,
        max_samples: int = 4096,
        *,
        clock=time.monotonic,
        ttft_slo_ms: float = 1500.0,
        tpot_slo_ms: float = 35.0,
        max_itl_slo_ms: float = 250.0,
    ) -> None:
        self.window_s = float(window_s)
        self.max_samples = int(max_samples)
        self.ttft_slo_ms = float(ttft_slo_ms)
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.max_itl_slo_ms = float(max_itl_slo_ms)
        self._clock = clock
        self._lock = threading.Lock()
        # deque of (ts, record-dict) — popleft pruning keeps the window exact
        self._samples: deque[tuple[float, dict[str, Any]]] = deque(maxlen=self.max_samples)

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #
    def record_request(
        self,
        *,
        tenant_id: str = "default",
        ttft_ms: float,
        tpot_ms: float,
        max_itl_ms: float = 0.0,
        e2e_ms: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        dspark_accepted: int = 0,
        pld_accepted: int = 0,
        preempt_count: int = 0,
        finish_reason: str = "stop",
        is_error: bool = False,
        now: Optional[float] = None,
    ) -> None:
        ts = float(self._clock() if now is None else now)
        fr = str(finish_reason)
        err_finish = (
            bool(is_error)
            or fr in ("error", "cancelled", "deadline_exceeded")
            or fr.startswith("error:")
        )
        rec = {
            "tenant_id": str(tenant_id),
            "ttft_ms": max(0.0, float(ttft_ms)),
            "tpot_ms": max(0.0, float(tpot_ms)),
            "max_itl_ms": max(0.0, float(max_itl_ms)),
            "e2e_ms": max(0.0, float(e2e_ms)),
            "prompt_tokens": int(prompt_tokens),
            "cached_tokens": int(cached_tokens),
            "completion_tokens": int(completion_tokens),
            "dspark_accepted": int(dspark_accepted),
            "pld_accepted": int(pld_accepted),
            "preempt_count": int(preempt_count),
            "finish_reason": fr,
            "is_error": err_finish,
            "good": (
                not err_finish
                and float(ttft_ms) <= self.ttft_slo_ms
                and float(tpot_ms) <= self.tpot_slo_ms
                and float(max_itl_ms) <= self.max_itl_slo_ms
            ),
        }
        with self._lock:
            self._samples.append((ts, rec))
            self._prune_locked(ts)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    # ------------------------------------------------------------------ #
    # Jain's fairness index
    # ------------------------------------------------------------------ #
    @staticmethod
    def compute_jains_fairness_index(values: Sequence[float]) -> float:
        """Exact Jain's fairness index: (sum x)^2 / (n * sum x^2) in [0, 1]."""
        xs = [float(v) for v in values]
        n = len(xs)
        if n == 0:
            return 1.0
        s1 = sum(xs)
        s2 = sum(x * x for x in xs)
        if s2 == 0.0:
            return 1.0
        return (s1 * s1) / (n * s2)

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #
    def snapshot(self, now: Optional[float] = None, *, since: float | None = None) -> dict[str, Any]:
        """Limit the rolling window to completions after a previous snapshot's server time."""
        ts_now = float(self._clock() if now is None else now)
        with self._lock:
            self._prune_locked(ts_now)
            window = [rec for ts, rec in self._samples if since is None or ts > since]
            start = self._samples[0][0] if self._samples else ts_now - self.window_s
        if since is not None:
            start = max(start, since)
        span = max(0.0, min(self.window_s, ts_now - start))
        return self._build_snapshot(window, span, ts_now)

    def _build_snapshot(
        self, window: list[dict[str, Any]], span_s: float, now: float
    ) -> dict[str, Any]:
        ttfts = [r["ttft_ms"] for r in window]
        cached_ttfts = [r["ttft_ms"] for r in window if r["cached_tokens"] > 0]
        cold_ttfts = [r["ttft_ms"] for r in window if r["cached_tokens"] == 0]
        warm_uncached_ttfts = [
            r["ttft_ms"]
            for r in window
            if max(0, r["prompt_tokens"] - r["cached_tokens"]) < 4096
        ]
        heavy_cold_ttfts = [
            r["ttft_ms"]
            for r in window
            if max(0, r["prompt_tokens"] - r["cached_tokens"]) >= 65536
        ]
        cold_100k_ttfts = [
            r["ttft_ms"]
            for r in window
            if max(0, r["prompt_tokens"] - r["cached_tokens"]) >= 100_000
        ]
        tpots = [r["tpot_ms"] for r in window]
        itls = [r["max_itl_ms"] for r in window]

        good = [r for r in window if r["good"]]
        n = len(window)
        good_n = len(good)
        good_ratio = (good_n / n) if n else 1.0
        good_completion_tokens = sum(r["completion_tokens"] for r in good)
        goodput_tps = good_completion_tokens / span_s if span_s > 0 else 0.0

        # per-tenant breakdown
        per_tenant: dict[str, dict[str, Any]] = {}
        tenant_rates: list[float] = []
        by_tenant: dict[str, list[dict[str, Any]]] = {}
        for r in window:
            by_tenant.setdefault(r["tenant_id"], []).append(r)
        for tenant, recs in sorted(by_tenant.items()):
            t_good = sum(1 for r in recs if r["good"])
            t_tokens = sum(r["completion_tokens"] for r in recs)
            t_good_tokens = sum(r["completion_tokens"] for r in recs if r["good"])
            t_rate = t_tokens / span_s if span_s > 0 else 0.0
            tenant_rates.append(t_rate)
            per_tenant[tenant] = {
                "requests": len(recs),
                "goodput_ratio": t_good / len(recs) if recs else 1.0,
                "completion_tokens": t_tokens,
                "good_completion_tokens": t_good_tokens,
                "token_rate_per_s": t_rate,
                "ttft_ms": _summary([r["ttft_ms"] for r in recs]),
                "tpot_ms": _summary([r["tpot_ms"] for r in recs]),
                "max_itl_ms": _summary([r["max_itl_ms"] for r in recs]),
            }

        jains = self.compute_jains_fairness_index(tenant_rates)

        completion_tokens = sum(r["completion_tokens"] for r in window)
        prompt_tokens = sum(r["prompt_tokens"] for r in window)
        cached_tokens = sum(r["cached_tokens"] for r in window)
        dspark = sum(r["dspark_accepted"] for r in window)
        pld = sum(r["pld_accepted"] for r in window)
        preempts = sum(r["preempt_count"] for r in window)
        finish_reasons: dict[str, int] = {}
        for r in window:
            finish_reasons[r["finish_reason"]] = finish_reasons.get(r["finish_reason"], 0) + 1

        return {
            "window_s": self.window_s,
            "span_s": span_s,
            "sample_count": n,
            "now": now,
            "slo": {
                "ttft_ms": self.ttft_slo_ms,
                "tpot_ms": self.tpot_slo_ms,
                "max_itl_ms": self.max_itl_slo_ms,
            },
            "ttft_ms": _summary(ttfts),
            "cached_ttft_ms": _summary(cached_ttfts),
            "cold_ttft_ms": _summary(cold_ttfts),
            "warm_ttft_ms": _summary(warm_uncached_ttfts),
            "heavy_cold_ttft_ms": _summary(heavy_cold_ttfts),
            "cold_100k_ttft_ms": _summary(cold_100k_ttfts),
            "tpot_ms": _summary(tpots),
            "max_itl_ms": _summary(itls),
            "goodput": {
                "good_ratio": good_ratio,
                "good_requests": good_n,
                "total_requests": n,
                "tokens_per_sec": goodput_tps,
                "good_completion_tokens": good_completion_tokens,
            },
            "jains_fairness_index": jains,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "dspark_accepted_tokens": dspark,
            "pld_accepted_tokens": pld,
            "preemption_count": preempts,
            "finish_reasons": finish_reasons,
            "per_tenant": per_tenant,
        }

    # ------------------------------------------------------------------ #
    # Prometheus rendering
    # ------------------------------------------------------------------ #
    def render_prometheus(self, extra_gauges: dict[str, float] | None = None) -> str:
        snap = self.snapshot()
        lines: list[str] = []

        help_seen: set[str] = set()

        def metric(name: str, help_text: str, mtype: str, value: float, labels: dict[str, str] | None = None) -> None:
            if name not in help_seen:
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {mtype}")
                help_seen.add(name)
            if labels:
                label_str = ",".join(f'{k}={quote_prometheus_label(v)}' for k, v in labels.items())
                key = f"{name}{{{label_str}}}"
            else:
                key = name
            lines.append(f"{key} {value}")

        def summary_metrics(prefix: str, help_text: str, s: dict[str, float], tenant: str | None = None) -> None:
            labels = {"tenant": tenant} if tenant is not None else None
            for q in ("p50", "p95", "p99"):
                metric(f"{prefix}_{q}", f"{help_text} ({q})", "gauge", s[q], labels)
            metric(f"{prefix}_mean", f"{help_text} (mean)", "gauge", s["mean"], labels)

        metric("inkling_slo_window_samples", "Samples in the rolling SLO window", "gauge", float(snap["sample_count"]))
        for name, key, help_text in (
            ("inkling_ttft_ms", "ttft_ms", "Time to first token (ms)"),
            ("inkling_cached_ttft_ms", "cached_ttft_ms", "Time to first token with cache hits (ms)"),
            ("inkling_cold_ttft_ms", "cold_ttft_ms", "Time to first token on cold prefill (ms)"),
            ("inkling_warm_ttft_ms", "warm_ttft_ms", "Time to first token on <4K uncached tokens (ms)"),
            ("inkling_heavy_cold_ttft_ms", "heavy_cold_ttft_ms", "Time to first token on >=64K uncached tokens (ms)"),
            ("inkling_cold_100k_ttft_ms", "cold_100k_ttft_ms", "Time to first token on >=100K uncached tokens (ms)"),
            ("inkling_tpot_ms", "tpot_ms", "Time per output token (ms)"),
            ("inkling_max_itl_ms", "max_itl_ms", "Worst inter-token latency per stream (ms)"),
        ):
            summary_metrics(name, help_text, snap[key])
        metric("inkling_goodput_ratio", "Fraction of requests meeting all SLOs", "gauge", snap["goodput"]["good_ratio"])
        metric("inkling_goodput_tokens_per_second", "Goodput tokens per second in window", "gauge", snap["goodput"]["tokens_per_sec"])
        metric("inkling_goodput_requests", "Requests in window meeting all SLOs", "gauge", float(snap["goodput"]["good_requests"]))
        metric("inkling_jains_fairness_index", "Jain's fairness index over tenant token rates", "gauge", snap["jains_fairness_index"])
        metric("inkling_completion_tokens_total", "Completion tokens in window", "counter", float(snap["completion_tokens"]))
        metric("inkling_prompt_tokens_total", "Prompt tokens in window", "counter", float(snap["prompt_tokens"]))
        metric("inkling_cached_tokens_total", "Cached prompt tokens in window", "counter", float(snap["cached_tokens"]))
        metric("inkling_dspark_accepted_tokens_total", "DSpark draft tokens accepted", "counter", float(snap["dspark_accepted_tokens"]))
        metric("inkling_pld_accepted_tokens_total", "Prompt-lookup draft tokens accepted", "counter", float(snap["pld_accepted_tokens"]))
        metric("inkling_preemptions_total", "Scheduler preemptions in window", "counter", float(snap["preemption_count"]))
        for tenant, per in snap["per_tenant"].items():
            labels = {"tenant": tenant}
            metric("inkling_tenant_goodput_ratio", "Per-tenant goodput ratio", "gauge", per["goodput_ratio"], labels)
            metric("inkling_tenant_token_rate_per_second", "Per-tenant completion token rate", "gauge", per["token_rate_per_s"], labels)
            metric("inkling_tenant_requests", "Per-tenant requests in window", "gauge", float(per["requests"]), labels)
            summary_metrics("inkling_tenant_ttft_ms", "Per-tenant TTFT (ms)", per["ttft_ms"], tenant)
        if extra_gauges:
            for name, value in extra_gauges.items():
                metric(name, f"External gauge {name}", "gauge", float(value))
        return "\n".join(lines) + "\n"


def format_dspark_split_key(
    padded_batch_size: int,
    adaptive_verify: bool,
    resumed: bool,
) -> str:
    """Format canonical DSpark split key: ``b{B}_adapt{0|1}_{warm|cold}``."""
    b = max(1, int(padded_batch_size))
    adapt = 1 if adaptive_verify else 0
    warm_cold = "warm" if resumed else "cold"
    return f"b{b}_adapt{adapt}_{warm_cold}"


def _clean_delta_number(value: float) -> int | float:
    val = float(value)
    return int(val) if val.is_integer() else round(val, 4)


def _sanitize_client_tag(raw: Any, *, max_length: int = 128) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.split())
    if not cleaned:
        return ""
    return cleaned[:max_length]


def resolve_client_tag(
    headers: Any = None,
    tenant_id: Optional[str] = None,
    *,
    max_length: int = 128,
) -> str:
    """Resolve client counter tag from ``x-torad-client`` / ``x-client-name`` / ``tenant_id`` / ``"default"``."""
    if headers is not None:
        get_fn = getattr(headers, "get", None)
        if callable(get_fn):
            for hdr_name in ("x-torad-client", "x-client-name"):
                val = get_fn(hdr_name)
                if val is None and isinstance(headers, Mapping):
                    for k, v in headers.items():
                        if isinstance(k, str) and k.lower() == hdr_name:
                            val = v
                            break
                cleaned = _sanitize_client_tag(val, max_length=max_length)
                if cleaned:
                    return cleaned
    cleaned_tenant = _sanitize_client_tag(tenant_id, max_length=max_length)
    if cleaned_tenant:
        return cleaned_tenant
    return "default"


class ClientRequestCounterRegistry:
    """Thread-safe bounded-LRU per-client request & token counter registry."""

    def __init__(self, *, max_clients: int = 256) -> None:
        self.max_clients = max(1, int(max_clients))
        self._lock = threading.Lock()
        self._clients: OrderedDict[str, dict[str, int]] = OrderedDict()
        self._totals: dict[str, int] = {
            "requests": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "device_prefilled_tokens": 0,
            "decoded_tokens": 0,
        }
        self._evicted_clients: int = 0

    def record(
        self,
        client: str,
        *,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        device_prefilled_tokens: int = 0,
        decoded_tokens: int = 0,
        is_error: bool = False,
    ) -> None:
        key = _sanitize_client_tag(client) or "default"
        p_tok = max(0, int(prompt_tokens))
        c_tok = max(0, int(cached_tokens))
        dev_pf = max(0, int(device_prefilled_tokens))
        dec_tok = max(0, int(decoded_tokens))
        err_inc = 1 if is_error else 0
        with self._lock:
            self._totals["requests"] += 1
            self._totals["errors"] += err_inc
            self._totals["prompt_tokens"] += p_tok
            self._totals["cached_tokens"] += c_tok
            self._totals["device_prefilled_tokens"] += dev_pf
            self._totals["decoded_tokens"] += dec_tok

            rec = self._clients.get(key)
            if rec is not None:
                self._clients.move_to_end(key)
            else:
                while len(self._clients) >= self.max_clients:
                    self._clients.popitem(last=False)
                    self._evicted_clients += 1
                rec = {
                    "requests": 0,
                    "errors": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "device_prefilled_tokens": 0,
                    "decoded_tokens": 0,
                }
                self._clients[key] = rec
            rec["requests"] += 1
            rec["errors"] += err_inc
            rec["prompt_tokens"] += p_tok
            rec["cached_tokens"] += c_tok
            rec["device_prefilled_tokens"] += dev_pf
            rec["decoded_tokens"] += dec_tok

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {k: dict(v) for k, v in self._clients.items()}

    def totals(self) -> dict[str, int]:
        with self._lock:
            out = dict(self._totals)
            out["tracked_clients"] = len(self._clients)
            out["evicted_clients"] = self._evicted_clients
            return out


class RollingDeltaWindow:
    """Rolling window of cumulative-counter deltas over the last N observations.

    Feed it samples of a pair of monotonically increasing counters (steps,
    accepted); it records the delta between consecutive samples and keeps the
    last ``window`` observations. ``window_avg_accepted`` is the accepted
    tokens per step over that window, which is what rolls the DSpark
    acceptance check off the boot totals and onto recent behavior.

    Also tracks per-split rolling deltas keyed by
    ``(padded_batch_size, adaptive_verify, resumed_or_cold)`` (e.g.
    ``"b1_adapt0_warm"``, ``"b1_adapt0_cold"``, ``"b8_adapt0_warm"``).
    """

    def __init__(self, window: int = 64, *, max_splits: int = 128) -> None:
        self.window = max(1, int(window))
        self.max_splits = max(1, int(max_splits))
        self._deltas: deque[tuple[float, float]] = deque(maxlen=self.window)
        self._last: Optional[tuple[float, float]] = None
        self._split_deltas: OrderedDict[str, deque[tuple[float, float]]] = OrderedDict()
        self._split_last: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def _get_split_queue_locked(self, split_key: str) -> deque[tuple[float, float]]:
        q = self._split_deltas.get(split_key)
        if q is not None:
            self._split_deltas.move_to_end(split_key)
            return q
        while len(self._split_deltas) >= self.max_splits:
            evicted_key, _ = self._split_deltas.popitem(last=False)
            self._split_last.pop(evicted_key, None)
        q = deque(maxlen=self.window)
        self._split_deltas[split_key] = q
        return q

    def observe_cumulative(self, steps: float, accepted: float) -> bool:
        """Observe cumulative (steps, accepted) counters; returns True if a delta was recorded."""
        with self._lock:
            if self._last is None:
                self._last = (float(steps), float(accepted))
                return False
            last_steps, last_accepted = self._last
            d_steps = float(steps) - last_steps
            d_acc = float(accepted) - last_accepted
            if d_steps < 0 or d_acc < 0:
                # Counter reset (e.g. engine restart): re-baseline without recording.
                self._last = (float(steps), float(accepted))
                return False
            self._last = (float(steps), float(accepted))
            if d_steps == 0:
                return False
            self._deltas.append((d_steps, d_acc))
            return True

    def observe_split_delta(
        self,
        split_key: Optional[str] = None,
        *,
        padded_batch_size: int = 1,
        adaptive_verify: bool = False,
        resumed: bool = False,
        steps_delta: float,
        accepted_delta: float,
    ) -> bool:
        """Record a direct `(steps_delta, accepted_delta)` observation for one split."""
        d_steps = float(steps_delta)
        d_acc = float(accepted_delta)
        if d_steps <= 0 or d_acc < 0:
            return False
        key = (
            str(split_key)
            if split_key
            else format_dspark_split_key(padded_batch_size, adaptive_verify, resumed)
        )
        with self._lock:
            q = self._get_split_queue_locked(key)
            q.append((d_steps, d_acc))
            return True

    def observe_split_cumulative(
        self,
        split_key: str,
        steps: float,
        accepted: float,
        *,
        baseline_zero: bool = False,
    ) -> bool:
        """Observe cumulative `(steps, accepted)` for a split key; returns True if a delta was recorded."""
        key = str(split_key)
        cur_steps = float(steps)
        cur_acc = float(accepted)
        with self._lock:
            prev = self._split_last.get(key)
            if prev is None:
                if not baseline_zero:
                    self._split_last[key] = (cur_steps, cur_acc)
                    return False
                last_steps, last_acc = 0.0, 0.0
            else:
                last_steps, last_acc = prev
            d_steps = cur_steps - last_steps
            d_acc = cur_acc - last_acc
            if d_steps < 0 or d_acc < 0:
                self._split_last[key] = (cur_steps, cur_acc)
                return False
            self._split_last[key] = (cur_steps, cur_acc)
            if d_steps == 0:
                return False
            q = self._get_split_queue_locked(key)
            q.append((d_steps, d_acc))
            return True

    def observe_splits_cumulative(
        self,
        split_totals: Mapping[str, Mapping[str, float | int]],
        *,
        baseline_zero: bool = False,
    ) -> int:
        """Observe a map of `{split_key: {'steps': ..., 'accepted': ...}}` cumulative counters."""
        recorded = 0
        for split_key, rec in split_totals.items():
            if not isinstance(rec, Mapping):
                continue
            steps = rec.get("steps", 0)
            accepted = rec.get("accepted", rec.get("accepted_tokens", 0))
            if self.observe_split_cumulative(
                str(split_key),
                float(steps),
                float(accepted),
                baseline_zero=baseline_zero,
            ):
                recorded += 1
        return recorded

    def window_avg_accepted(self) -> float:
        with self._lock:
            total_steps = sum(d[0] for d in self._deltas)
            if total_steps <= 0:
                return 0.0
            return sum(d[1] for d in self._deltas) / total_steps

    def _split_stats_locked(self) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for key in sorted(self._split_deltas):
            q = self._split_deltas[key]
            total_steps = sum(d[0] for d in q)
            total_acc = sum(d[1] for d in q)
            out[key] = {
                "observations": len(q),
                "steps_delta": _clean_delta_number(total_steps),
                "accepted_delta": _clean_delta_number(total_acc),
                "mean_accepted_per_step": round(total_acc / total_steps, 4) if total_steps > 0 else 0.0,
            }
        return out

    def split_stats(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return self._split_stats_locked()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_steps = sum(d[0] for d in self._deltas)
            total_acc = sum(d[1] for d in self._deltas)
            mean_acc = total_acc / total_steps if total_steps > 0 else 0.0
            return {
                "window": self.window,
                "observations": len(self._deltas),
                "steps_delta": _clean_delta_number(total_steps),
                "accepted_delta": _clean_delta_number(total_acc),
                "window_dspark_avg_accepted": mean_acc,
                "mean_accepted_per_step": round(mean_acc, 4),
                "by_split": self._split_stats_locked(),
            }


# =========================================================================
# 2. DynamicInterleavePacerV3
# =========================================================================

class DynamicInterleavePacerV3:
    """Closed-loop controller for decode steps per prefill chunk.

    Watches the rolling P95 of the worst per-stream ITL (worst inter-token gap)
    and stretches decode-priority when streaming ITL approaches the stall SLO,
    or lets prefills accelerate when decode pressure is low and queued prefills
    are waiting. Stateless: `recommend` is a pure function of its inputs.
    """

    def __init__(
        self,
        base_decode_steps_per_prefill: int = 2,
        base_prefill_budget: int = 1024,
        min_prefill_budget: int = 256,
        max_prefill_budget: int = 4096,
        max_itl_slo_ms: float = 250.0,
        ttft_slo_ms: float = 1500.0,
    ) -> None:
        self.base_decode_steps_per_prefill = int(base_decode_steps_per_prefill)
        self.base_prefill_budget = int(base_prefill_budget)
        self.min_prefill_budget = int(min_prefill_budget)
        self.max_prefill_budget = int(max_prefill_budget)
        self.max_itl_slo_ms = float(max_itl_slo_ms)
        self.ttft_slo_ms = float(ttft_slo_ms)

    def recommend(
        self,
        *,
        max_itl_p95_ms: float,
        ttft_p95_ms: float,
        active_decodes: int,
        prefilling_count: int,
    ) -> tuple[int, int]:
        """Return `(decode_steps_per_prefill, prefill_token_budget)` for this tick."""
        if active_decodes <= 0:
            return 0, self.max_prefill_budget

        itl_budget = 0.8 * self.max_itl_slo_ms
        itl_ok = 0.4 * self.max_itl_slo_ms

        if max_itl_p95_ms > itl_budget:
            # Streaming is close to stalling — starve prefills, feed decodes.
            return self.base_decode_steps_per_prefill * 2, max(
                self.min_prefill_budget, self.base_prefill_budget // 2
            )
        if prefilling_count >= 2 and max_itl_p95_ms < itl_ok:
            # Headroom: let queued prefills drain faster.
            return (
                max(1, self.base_decode_steps_per_prefill // 2),
                min(self.max_prefill_budget, self.base_prefill_budget * min(4, prefilling_count)),
            )
        return self.base_decode_steps_per_prefill, self.base_prefill_budget


# =========================================================================
# 3. MultiAgentTraceLoadgenV3
# =========================================================================

class MultiAgentTraceLoadgenV3:
    """Deterministic multi-agent tool-use trace generator + ASGI SSE replay driver."""

    _FILLER = (
        "The deployment record shows the change landed cleanly; metrics stayed flat, "
        "alerts stayed quiet, and no rollbacks fired. Operators confirmed the new shard "
        "balanced evenly and the scheduler's preemption counters held steady throughout."
    )

    def build_agent_traces(
        self,
        num_agents: int = 4,
        turns_per_agent: int = 3,
        *,
        shared_system_chars: int = 2048,
        tool_result_chars: int = 512,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        """Build one trace per (agent, turn) with growing tool history.

        Every trace carries the same shared system+tools prefix so prefix caching
        hits across agents, a tenant id mixing interactive (even agents) and
        background (odd agents) tenants, and a message list whose tool history grows
        by one `tool_result` per turn.
        """
        rng = random.Random(seed)
        shared_system = self._pad_to("You are Inkling, a helpful assistant for multi-step agentic tool use. ", shared_system_chars)
        tools = self._build_tools()
        traces: list[dict[str, Any]] = []
        for agent in range(num_agents):
            tenant_id = f"interactive-{agent // 2}" if agent % 2 == 0 else f"background-{agent // 2}"
            task = f"Investigate latency regression in service shard-{agent} (build 2024-11-{(agent % 27) + 1:02d})."
            history: list[dict[str, Any]] = [{"role": "user", "content": task}]
            for turn in range(turns_per_agent):
                tool_name = ["read_file", "run_query", "get_metrics"][turn % 3]
                tool_call_id = f"toolu_{agent:02d}_{turn:02d}"
                tool_result = self._pad_to(
                    f"{tool_name} result for shard-{agent}: "
                    + " ".join(f"m{k}=ok r={rng.random():.3f}" for k in range(8))
                    + ". ",
                    tool_result_chars,
                )
                # Snapshot the history for this turn, then extend it for the next.
                messages = [dict(m) for m in history]
                traces.append(
                    {
                        "tenant_id": tenant_id,
                        "agent_id": agent,
                        "turn": turn,
                        "model": "inkling2-small",
                        "system": shared_system,
                        "tools": tools,
                        "messages": messages,
                        "max_tokens": 512,
                    }
                )
                history.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tool_call_id,
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps({"shard": agent, "turn": turn}),
                                },
                            }
                        ],
                    }
                )
                history.append({"role": "tool", "tool_call_id": tool_call_id, "content": tool_result})
        return traces

    def _pad_to(self, head: str, total: int) -> str:
        rep = self._FILLER
        out = head
        while len(out) < total:
            out += rep
        return out[:total]

    def _build_tools(self) -> list[dict[str, Any]]:
        def fn(name: str, desc: str, props: dict[str, Any]) -> dict[str, Any]:
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                    },
                },
            }

        return [
            fn("read_file", "Read a file from the shard", {"path": {"type": "string"}}),
            fn("run_query", "Run a read-only SQL query", {"sql": {"type": "string"}}),
            fn("get_metrics", "Fetch recent metrics", {"metric": {"type": "string"}}),
        ]

    # ------------------------------------------------------------------ #
    # ASGI replay
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_payload(trace: dict[str, Any], protocol: str) -> tuple[str, dict[str, Any], dict[str, str]]:
        headers = {"x-tenant-id": str(trace["tenant_id"])}
        if protocol == "anthropic":
            tools = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"],
                }
                for t in trace["tools"]
            ]
            payload: dict[str, Any] = {
                "model": trace["model"],
                "max_tokens": trace["max_tokens"],
                "stream": True,
                "system": trace["system"],
                "tools": tools,
                "messages": [_anthropic_message(m) for m in trace["messages"]],
            }
            return "/v1/messages", payload, headers
        payload = {
            "model": trace["model"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "system", "content": trace["system"]},
                *trace["messages"],
            ],
            "tools": trace["tools"],
        }
        return "/v1/chat/completions", payload, headers

    async def run_asgi_replay(
        self,
        app: Any,
        traces: list[dict[str, Any]],
        *,
        protocol: Literal["anthropic", "openai"] = "anthropic",
        concurrency: int = 4,
        recorder: RollingSLORecorderV3 | None = None,
    ) -> dict[str, Any]:
        """Replay traces against an ASGI app, measuring TTFT / inter-chunk gaps / TPOT."""
        import httpx

        sem = asyncio.Semaphore(max(1, concurrency))
        results: list[dict[str, Any]] = []

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            timeout=httpx.Timeout(60.0),
        ) as client:

            async def _one(trace: dict[str, Any]) -> dict[str, Any]:
                async with sem:
                    path, payload, headers = self._to_payload(trace, protocol)
                    start = time.perf_counter()
                    first_byte_ts: float | None = None
                    last_ts: float | None = None
                    max_gap = 0.0
                    chunks = 0
                    completion_tokens = 0
                    input_tokens = 0
                    cached_tokens = 0
                    finish_reason = "stop"
                    async with client.stream("POST", path, json=payload, headers=headers) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            now = time.perf_counter()
                            line = line.strip()
                            if not line:
                                continue
                            if line.startswith(":"):  # keepalive comment
                                continue
                            if line.startswith("event:"):
                                continue  # event name tracked implicitly by data payload
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                obj = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            if "error" in obj:
                                finish_reason = "error"
                                break
                            if first_byte_ts is None:
                                first_byte_ts = now
                            if last_ts is not None:
                                gap = (now - last_ts) * 1000.0
                                if gap > max_gap:
                                    max_gap = gap
                            last_ts = now
                            if protocol == "openai":
                                usage = obj.get("usage") or {}
                                if usage:
                                    completion_tokens = int(usage.get("completion_tokens") or 0)
                                    input_tokens = int(usage.get("prompt_tokens") or 0)
                                    cached_tokens = int(
                                        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                    )
                                choices = obj.get("choices") or []
                                if choices and choices[0].get("finish_reason"):
                                    finish_reason = choices[0]["finish_reason"]
                                if any((c.get("delta") or {}) for c in choices):
                                    chunks += 1
                            else:  # anthropic
                                ctype = obj.get("type")
                                if ctype == "message_start":
                                    usage = (obj.get("message") or {}).get("usage") or {}
                                    cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
                                    created_tokens = int(usage.get("cache_creation_input_tokens") or 0)
                                    input_tokens = int(usage.get("input_tokens") or 0) + created_tokens + cached_tokens
                                elif ctype == "content_block_delta":
                                    chunks += 1
                                elif ctype == "message_delta":
                                    usage = obj.get("usage") or {}
                                    completion_tokens = int(usage.get("output_tokens") or 0)
                                    delta = obj.get("delta") or {}
                                    if delta.get("stop_reason"):
                                        finish_reason = delta["stop_reason"]
                                elif ctype == "message_stop":
                                    pass
                    end = time.perf_counter()
                    ttft_ms = max(0.0, (first_byte_ts if first_byte_ts is not None else end) - start) * 1000.0
                    decode_span_ms = max(0.0, end - (first_byte_ts if first_byte_ts is not None else end)) * 1000.0
                    tpot_ms = (decode_span_ms / max(completion_tokens, 1)) if completion_tokens else 0.0
                    rec = {
                        "tenant_id": trace["tenant_id"],
                        "agent_id": trace["agent_id"],
                        "turn": trace["turn"],
                        "ttft_ms": ttft_ms,
                        "tpot_ms": tpot_ms,
                        "max_itl_ms": max_gap,
                        "e2e_ms": max(0.0, end - start) * 1000.0,
                        "prompt_tokens": input_tokens,
                        "completion_tokens": completion_tokens,
                        "cached_tokens": cached_tokens,
                        "finish_reason": finish_reason,
                        "chunks": chunks,
                    }
                    if recorder is not None:
                        recorder.record_request(
                            tenant_id=trace["tenant_id"],
                            ttft_ms=rec["ttft_ms"],
                            tpot_ms=rec["tpot_ms"],
                            max_itl_ms=rec["max_itl_ms"],
                            e2e_ms=rec["e2e_ms"],
                            prompt_tokens=rec["prompt_tokens"],
                            completion_tokens=rec["completion_tokens"],
                            cached_tokens=rec["cached_tokens"],
                            finish_reason=rec["finish_reason"],
                        )
                    return rec

            results = await asyncio.gather(*[_one(trace) for trace in traces])

        n = len(results)
        if n == 0:
            return {"requests": 0}

        def _p(vals: list[float], q: float) -> float:
            return float(_quantile(sorted(vals), q))

        ttfts = [r["ttft_ms"] for r in results]
        itls = [r["max_itl_ms"] for r in results]
        return {
            "requests": n,
            "protocol": protocol,
            "ttft_ms": {
                "p50": _p(ttfts, 0.50),
                "p95": _p(ttfts, 0.95),
                "p99": _p(ttfts, 0.99),
            },
            "max_itl_ms": {
                "p50": _p(itls, 0.50),
                "p95": _p(itls, 0.95),
                "p99": _p(itls, 0.99),
            },
            "tpot_ms_mean": sum(r["tpot_ms"] for r in results) / n,
            "total_completion_tokens": sum(r["completion_tokens"] for r in results),
            "traces": results,
        }


def _anthropic_message(m: dict[str, Any]) -> dict[str, Any]:
    role = m["role"]
    if role == "tool":
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", "toolu_unknown"),
                    "content": m.get("content") or "",
                }
            ],
        }
    if role == "assistant":
        content: list[dict[str, Any]] = []
        if m.get("content"):
            content.append({"type": "text", "text": m["content"]})
        for tc in m.get("tool_calls", []):
            try:
                arguments = json.loads(tc["function"]["arguments"])
            except (KeyError, json.JSONDecodeError):
                arguments = {}
            content.append(
                {
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "input": arguments,
                }
            )
        return {"role": "assistant", "content": content}
    return {"role": role, "content": m.get("content") or ""}
