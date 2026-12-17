# cython: annotation_typing=False
"""Track request activity and per-stage latency."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Tuple
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.observability.flight import SCHEDULER_PHASE_MS, ServingFlightRecorderV3
from torad_tpu.scheduler.policy.quota import TenantCostLedgerV3
from torad_tpu.observability.savings import PromptCacheSavingsLedgerV3, compute_prompt_cache_attribution
from torad_tpu.observability.slo import RollingSLORecorderV3
from torad_tpu.scheduler.policy.shaping import TenantQoSShaperV3


class _ActivityTracker:
    """Thread-safe in-flight request counter & idle clock for scale-to-zero telemetry."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._inflight: int = 0
        self._total_requests: int = 0
        self._last_activity: float = float(clock())

    def enter(self) -> None:
        with self._lock:
            self._inflight += 1
            self._total_requests += 1
            self._last_activity = float(self._clock())

    @property
    def total_requests(self) -> int:
        with self._lock:
            return self._total_requests

    def exit(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            self._last_activity = float(self._clock())

    def record_completed_without_enter(self) -> None:
        with self._lock:
            self._total_requests += 1
            self._last_activity = float(self._clock())

    def snapshot(self, *, scheduler_busy: bool = False) -> Tuple[int, float]:
        with self._lock:
            inflight = self._inflight
            if inflight > 0 or scheduler_busy:
                return inflight, 0.0
            idle = max(0.0, float(self._clock()) - self._last_activity)
            return 0, round(idle, 2)


class _SLOSpan:
    """Per-request wall-clock TTFT/TPOT/max-ITL tracker feeding SLO, QoS & FlightRecorder."""

    def __init__(
        self,
        tid: str,
        recorder: RollingSLORecorderV3,
        clock: Callable[[], float],
        *,
        started_at: float | None = None,
        flight_recorder: Optional[ServingFlightRecorderV3] = None,
        qos_shaper: Optional[TenantQoSShaperV3] = None,
        quota_ledger: Optional[TenantCostLedgerV3] = None,
        prompt_cache_savings: Optional[PromptCacheSavingsLedgerV3] = None,
        qos_tier: str = "standard",
    ) -> None:
        self.tenant_id = tid
        self.recorder = recorder
        self.clock = clock
        self.flight_recorder = flight_recorder
        self.qos_shaper = qos_shaper
        self.quota_ledger = quota_ledger
        self.prompt_cache_savings = prompt_cache_savings
        self.qos_tier = qos_tier
        self.request_id: str = ""
        self.t0 = float(clock()) if started_at is None else started_at
        self.t_first: Optional[float] = None
        self.t_prev: Optional[float] = None
        self.max_itl_ms: float = 0.0
        self.trace_usage: dict[str, Any] = {}
        self.usage: dict[str, Any] = {}
        self.completion_tokens = 0
        self.recorded: bool = False
        self.released: bool = False

    def bind_request(self, req_id: str, prompt_tokens: int) -> None:
        self.request_id = str(req_id)
        if self.qos_shaper is not None:
            try:
                self.qos_shaper.on_request_started(
                    self.request_id, self.tenant_id, self.qos_tier  # type: ignore[arg-type]
                )
            except Exception:
                pass
        if self.flight_recorder is not None:
            try:
                self.flight_recorder.record(
                    "request_admit",
                    self.request_id,
                    tenant_id=self.tenant_id,
                    prompt_tokens=int(prompt_tokens),
                )
            except Exception:
                pass

    def on_chunk(self) -> None:
        now = float(self.clock())
        if self.t_first is None:
            self.t_first = now
        elif self.t_prev is not None:
            itl = max(0.0, (now - self.t_prev) * 1000.0)
            if itl > self.max_itl_ms:
                self.max_itl_ms = itl
        self.t_prev = now

    def finish(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        finish_reason: str,
        device_prefilled_tokens: Optional[int] = None,
        scheduler_accounting: dict[str, Any] | None = None,
        sampling: tuple[float, float] | None = None,
        is_error: bool = False,
    ) -> None:
        if self.recorded:
            return
        self.recorded = True
        now = float(self.clock())
        e2e_ms = max(0.0, (now - self.t0) * 1000.0)
        ttft_ms = (
            max(0.0, (self.t_first - self.t0) * 1000.0)
            if self.t_first is not None
            else e2e_ms
        )
        decode_ms = max(0.0, e2e_ms - ttft_ms)
        comp = max(0, int(completion_tokens))
        tpot_ms = (decode_ms / max(1, comp - 1)) if comp > 1 else 0.0
        p_toks = int(prompt_tokens)
        c_toks = int(cached_tokens)
        uncached_pf = (
            max(0, int(device_prefilled_tokens))
            if device_prefilled_tokens is not None
            else max(0, p_toks - c_toks)
        )
        self.completion_tokens = comp
        self.usage = {
            "prompt_tokens": p_toks,
            "cached_tokens": c_toks,
            "completion_tokens": comp,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "finish_reason": str(finish_reason),
        }
        self.trace_usage = dict(
            input_tokens=p_toks,
            cached_input_tokens=c_toks,
            output_tokens=comp,
            ttft_ms=ttft_ms,
            finish_reason=finish_reason,
        )
        self.recorder.record_request(
            tenant_id=self.tenant_id,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            max_itl_ms=self.max_itl_ms,
            e2e_ms=e2e_ms,
            prompt_tokens=p_toks,
            cached_tokens=c_toks,
            completion_tokens=comp,
            finish_reason=str(finish_reason),
            is_error=is_error,
        )
        if self.qos_shaper is not None:
            try:
                self.qos_shaper.on_tokens_served(
                    self.tenant_id,
                    self.qos_tier,  # type: ignore[arg-type]
                    uncached_prefill_tokens=uncached_pf,
                    cached_prefill_tokens=max(0, c_toks),
                    decode_tokens=comp,
                )
            except Exception:
                pass
        if self.quota_ledger is not None:
            try:
                self.quota_ledger.reconcile_completed(
                    self.tenant_id,
                    None,
                    actual_uncached_tokens=uncached_pf,
                    actual_cached_tokens=max(0, c_toks),
                    actual_decode_tokens=comp,
                    chip_ms=e2e_ms,
                )
            except Exception:
                pass
        if self.prompt_cache_savings is not None and not is_error:
            try:
                attr = compute_prompt_cache_attribution(
                    max(0, p_toks),
                    matched_cached_tokens=max(0, c_toks),
                    page_size=BLOCKSPEC_PAGE_SIZE,
                )
                self.prompt_cache_savings.record(self.tenant_id, attr)
            except Exception:
                pass
        if self.flight_recorder is not None:
            fr_str = str(finish_reason)
            if is_error:
                safe_fr = "cancelled" if "cancel" in fr_str or "disconnect" in fr_str else "error"
            else:
                safe_fr = fr_str if fr_str in ("stop", "length", "tool_calls", "cancelled", "error") else "stop"
            try:
                details = {}
                if scheduler_accounting is not None:
                    details = {key: scheduler_accounting.get(key) for key in SCHEDULER_PHASE_MS}
                    details.update(device_prefilled_tokens=uncached_pf, cached_tokens=c_toks)
                self.flight_recorder.record(
                    "request_done",
                    self.request_id,
                    tenant_id=self.tenant_id,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    max_itl_ms=self.max_itl_ms,
                    completion_tokens=comp,
                    **details,
                    temperature=sampling[0] if sampling else None,
                    top_p=sampling[1] if sampling else None,
                    finish_reason=safe_fr,
                )
                if self.max_itl_ms > 250.0:
                    self.flight_recorder.record(
                        "slo_breach",
                        self.request_id,
                        tenant_id=self.tenant_id,
                        max_itl_ms=self.max_itl_ms,
                        ttft_ms=ttft_ms,
                        tpot_ms=tpot_ms,
                        reason="slo",
                    )
            except Exception:
                pass

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        if self.qos_shaper is not None and self.request_id:
            try:
                self.qos_shaper.on_request_finished(self.request_id, self.tenant_id)
            except Exception:
                pass
