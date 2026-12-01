"""Production Direct-GGUF v3 HTTP Server & Continuous-Batching Scheduler for 4-Chip TPU v5p-8.

Used by both `torad-tpu-serve` (source-free ELF binary) when given a `.gguf` file or HTTPS URL
for `--model` and by `scripts/serve.py`.

Endpoints:
  - `GET  /health`              (liveness, HBM usage, model ID, DSpark status)
  - `GET  /metrics`             (prefill/decode counters, DSpark avg accepted tokens/step)
  - `GET  /v1/models`           (OpenAI model discovery)
  - `POST /v1/chat/completions` (OpenAI JSON + SSE with native `reasoning_content`, `content`,
                                 `tool_calls`, `reasoning_effort`)
  - `POST /v1/messages`         (Anthropic Messages JSON + SSE with `thinking`, `text`, `tool_use`)
"""

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
import hmac
import inspect
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, AsyncIterator, Callable, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.adaptive_sse_frame_coalescer import AdaptiveSSECoalescerPolicyV3
from models.inkling2_small.serving.background_warmer import BackgroundShapeWarmer
from models.inkling2_small.serving.agent_loop_circuit_breaker import AgentToolLoopBreakerV3
from models.inkling2_small.serving.anthropic_count_tokens_endpoint import AnthropicCountTokensPlannerV3
from models.inkling2_small.serving.anthropic_message_batches_bridge import AnthropicMessageBatchesAdapterV3
from models.inkling2_small.serving.anthropic_prompt_cache_breakpoints import AnthropicCacheBreakpointPlannerV3
from models.inkling2_small.serving.batch_sampling_entropy_governor import parse_request_sampling_params
from models.inkling2_small.serving.chat_format import (
    END_SAMPLING,
    ENDOFTEXT,
    Inkling2StreamParser,
    render_inkling2_prompt,
)
from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.scheduler import (
    AsyncLiveTPUv3Scheduler,
    IncrementalTokenizerDecoder,
    _ActiveDecode,
    _PendingRequest,
    _PrefillJob,
    aget_stream_item,
    recommend_global_kv_pages,
    resolve_stop_token_ids,
)
from models.inkling2_small.serving.compact_snapshot_and_autopin import AutoSystemPrefixDetectorV3
from models.inkling2_small.serving.canary_shadow_gate import CanaryShadowGateV3
from models.inkling2_small.serving.compaction_guard import (
    fit_compaction_messages_to_budget,
    is_compaction_request,
    resolve_advertised_context,
)
from models.inkling2_small.serving.context_chunk_dedup import IntraSessionBlockDeduplicatorV3
from models.inkling2_small.serving.disagg_kv_handoff import DisaggKVHandoffEndpointV3
from models.inkling2_small.serving.flight_recorder import ServingFlightRecorderV3
from models.inkling2_small.serving.kv_cache_topology_inspector import (
    KVCacheTopologyInspectorV3,
    format_topology_markdown,
)
from models.inkling2_small.serving.multi_replica_kv_directory import (
    FleetKVPageDirectoryV3,
    ReplicaKVDigestV3,
)
from models.inkling2_small.serving.multi_tenant_quota_ledger import TenantCostLedgerV3
from models.inkling2_small.serving.multi_turn_session_affinity_predictor import (
    AgentThinkTimePredictorV3,
)
from models.inkling2_small.serving.numerical_canary import (
    NumericalCanaryConfig,
    NumericalCanaryV3,
    is_numerical_canary_enabled,
)
from models.inkling2_small.serving.offline_batch_idle_filler import OfflineBatchIdleSpoolerV3
from models.inkling2_small.serving.openai_legacy_completions_fim_bridge import LegacyCompletionsAndFIMBridgeV3
from models.inkling2_small.serving.openai_responses_stateful_bridge import StatefulResponsesBridgeV3
from models.inkling2_small.serving.parallel_fork_beam_planner import ParallelSampleForkCoordinatorV3
from models.inkling2_small.serving.proactive_compaction_cache import ProactiveCompactionCoordinatorV3
from models.inkling2_small.serving.prometheus_fleet_exporter import (
    StatefulFleetAlertEvaluatorV3,
    render_engine_component_gauges,
)
from models.inkling2_small.serving.prompt_cache_savings_reporter import (
    PromptCacheSavingsLedgerV3,
    compute_prompt_cache_attribution,
)
from models.inkling2_small.serving.protocol_message_canonicalizer import (
    ProtocolMessageCanonicalizerV3,
    UnsupportedModalityError,
)
from models.inkling2_small.serving.qos_aging_admission_queue import StarvationFreeQoSAdmissionQueueV3
from models.inkling2_small.serving.request_admission_token_estimator import (
    PreTokenizationContextGuardV3,
)
from models.inkling2_small.serving.request_hedging_circuit_breaker import TailLatencyHedgerAndBreakerV3
from models.inkling2_small.serving.request_idempotency_deduplicator import IdempotencySingleflightRegistryV3
from models.inkling2_small.serving.response_format_and_json_healer import (
    ResponseFormatAndJSONCoordinatorV3,
    ResponseFormatValidationError,
)
from models.inkling2_small.serving.session_checkpoint_bundle import CrossUpgradeWarmStateBundleV3
from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3
from models.inkling2_small.serving.slo_telemetry import RollingSLORecorderV3
from models.inkling2_small.serving.speculative_tool_prefetch import SpeculativeTurnPrefetchCoordinatorV3
from models.inkling2_small.serving.spot_fleet_autoscaler import SpotFleetAutoscalerV3
from models.inkling2_small.serving.spot_preemption_live_evacuator import SpotPreemptionEvacuatorV3
from models.inkling2_small.serving.sse_anthropic_thinking_signature_codec import ThinkingBlockSignatureCodecV3
from models.inkling2_small.serving.sse_responses_event_streamer import ResponsesStreamAssemblerV3
from models.inkling2_small.serving.streaming_backpressure_mux import merge_stream_delta_dicts
from models.inkling2_small.serving.streaming_stop_sequence_holdback import StreamingStopSequenceHoldbackV3
from models.inkling2_small.serving.tenant_qos_shaper import TenantQoSShaperV3, classify_qos_tier
from models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket import (
    MultiDimensionalRateLimiterV3,
)
from models.inkling2_small.serving.tool_call_schema_healer import DeterministicToolCallHealerV3
from models.inkling2_small.serving.tool_choice_and_parallel_calls_governor import (
    ToolChoiceAndParallelGovernorV3,
    ToolChoiceConstraintError,
)
from models.inkling2_small.serving.turn_continuity import TurnTranscriptTokenCache
from models.inkling2_small.serving.utf8_byte_piece_and_surrogate_healer import sanitize_utf8_text_strict

V3_DIRECT_GGUF_KV_MODES: Tuple[str, ...] = ("int8", "int4", "hybrid_int4")
# Thinking Machines' official recommended sampling for Inkling 2 Small (agentic non-greedy default)
V3_DEFAULT_TEMPERATURE: float = 1.0
V3_DEFAULT_TOP_P: float = 1.0

# Zero-bubble off-thread detokenizing scheduler (`AsyncLiveTPUv3Scheduler`) is now the default
# `LiveTPUv3Scheduler`, preserving 100% drop-in API & subclass compatibility (`_emit_token`, etc.).
LiveTPUv3Scheduler = AsyncLiveTPUv3Scheduler


# ---------------------------------------------------------------------------
# Anthropic <-> Inkling 2 Message Conversion Helpers
# ---------------------------------------------------------------------------
def _anthropic_to_openai_messages(body: dict[str, Any]) -> Tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], Optional[str]]:
    """Convert an Anthropic `/v1/messages` request body into OpenAI-style messages, tools & effort."""
    out_msgs: list[dict[str, Any]] = []
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        out_msgs.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        parts = [str(b.get("text", "")) for b in sys_raw if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            out_msgs.append({"role": "system", "content": "\n".join(parts)})

    for m in body.get("messages") or []:
        role = str(m.get("role", "user"))
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out_msgs.append({"role": role, "content": ""})
            continue

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text", "")))
            elif btype == "thinking":
                reasoning_parts.append(str(blk.get("thinking", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif btype == "tool_result":
                res_c = blk.get("content", "")
                if isinstance(res_c, list):
                    res_c = "\n".join(
                        str(x.get("text", "")) for x in res_c if isinstance(x, dict) and x.get("type") == "text"
                    )
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": str(res_c),
                    }
                )
        if tool_results and role == "user":
            out_msgs.extend(tool_results)
            if text_parts:
                out_msgs.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            msg_d: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
            if reasoning_parts:
                msg_d["reasoning_content"] = "\n".join(reasoning_parts)
            if tool_calls:
                msg_d["tool_calls"] = tool_calls
            out_msgs.append(msg_d)

    tools_out: Optional[list[dict[str, Any]]] = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        tools_out = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            tools_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )

    effort: Optional[str] = None
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = str(thinking.get("type", "")).lower()
        if ttype == "disabled":
            effort = "none"
        elif thinking.get("effort"):
            effort = str(thinking["effort"])
        elif ttype in ("enabled", "adaptive"):
            budget = int(thinking.get("budget_tokens") or 0)
            if budget <= 0:
                effort = "high"
            elif budget <= 2048:
                effort = "low"
            elif budget <= 8192:
                effort = "medium"
            elif budget <= 24576:
                effort = "high"
            else:
                effort = "max"
    if body.get("reasoning_effort"):
        effort = str(body["reasoning_effort"])

    return out_msgs, tools_out, effort


def _check_api_key(request: Request, expected_api_key: Optional[str]) -> Optional[JSONResponse]:
    if not expected_api_key:
        return None
    presented: Optional[str] = None
    auth_hdr = request.headers.get("authorization")
    if auth_hdr:
        parts = auth_hdr.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()
    if presented is None:
        x_key = request.headers.get("x-api-key")
        if x_key:
            presented = x_key.strip()
    if presented is None or not hmac.compare_digest(presented, expected_api_key):
        return JSONResponse(
            status_code=401,
            content={"error": {"type": "authentication_error", "message": "Invalid or missing API key."}},
        )
    return None


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# FastAPI App (OpenAI + Anthropic + Health/Metrics)
# ---------------------------------------------------------------------------
_GCP_PREEMPTED_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"
_GCP_MAINTENANCE_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/maintenance-event"


class _ActivityTracker:
    """Thread-safe in-flight request counter & idle clock for scale-to-zero telemetry."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._inflight: int = 0
        self._last_activity: float = float(clock())

    def enter(self) -> None:
        with self._lock:
            self._inflight += 1
            self._last_activity = float(self._clock())

    def exit(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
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
        self.t0 = float(clock())
        self.t_first: Optional[float] = None
        self.t_prev: Optional[float] = None
        self.max_itl_ms: float = 0.0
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
        )
        if self.qos_shaper is not None:
            try:
                self.qos_shaper.on_tokens_served(
                    self.tenant_id,
                    self.qos_tier,  # type: ignore[arg-type]
                    uncached_prefill_tokens=max(0, p_toks - c_toks),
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
                    actual_uncached_tokens=max(0, p_toks - c_toks),
                    actual_cached_tokens=max(0, c_toks),
                    actual_decode_tokens=comp,
                    chip_ms=e2e_ms,
                )
            except Exception:
                pass
        if self.prompt_cache_savings is not None:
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
            safe_fr = fr_str if fr_str in ("stop", "length", "tool_calls", "cancelled", "error") else "stop"
            try:
                self.flight_recorder.record(
                    "request_done",
                    self.request_id,
                    tenant_id=self.tenant_id,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    max_itl_ms=self.max_itl_ms,
                    completion_tokens=comp,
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


def _probe_gcp_preempted_metadata(timeout_s: float = 0.5) -> Optional[bool]:
    """Query GCE/TPU metadata server once.

    Returns:
      - `True` if GCP signaled Spot preemption (`preempted=TRUE`) or host termination (`TERMINATE_ON_HOST_MAINTENANCE`)
      - `False` if running on GCP and healthy
      - `None` if metadata server is unreachable (off-GCP host / unit test)
    """
    req = urllib.request.Request(
        _GCP_PREEMPTED_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read(32).decode("utf-8", errors="ignore").strip().upper()
            if body == "TRUE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        return None
    mreq = urllib.request.Request(
        _GCP_MAINTENANCE_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(mreq, timeout=timeout_s) as resp:
            mbody = resp.read(64).decode("utf-8", errors="ignore").strip().upper()
            if mbody == "TERMINATE_ON_HOST_MAINTENANCE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return False


class _GCPPreemptionWatcher:
    """Lightweight 1s daemon polling GCP's 30-second Spot preemption notice.

    Auto-disables cleanly on the very first unreachable probe when running off-GCP
    so local dev/tests incur zero background polling overhead or error logs.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_s: float = 1.0,
        probe_fn: Callable[[], Optional[bool]] = _probe_gcp_preempted_metadata,
    ) -> None:
        self._probe_fn = probe_fn
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._stop_ev = threading.Event()
        self._lock = threading.Lock()
        self._preempted: bool = False
        self._draining: bool = False
        self._on_gcp: Optional[bool] = None
        self._thread: Optional[threading.Thread] = None
        if enabled:
            self._thread = threading.Thread(
                target=self._run, name="torad-tpu-gcp-preempt", daemon=True
            )
            self._thread.start()

    @property
    def preempted(self) -> bool:
        with self._lock:
            return self._preempted

    @property
    def draining(self) -> bool:
        with self._lock:
            return self._draining

    def mark_draining(self, *, preempted: bool = False) -> None:
        with self._lock:
            self._draining = True
            if preempted:
                self._preempted = True

    def stop(self) -> None:
        self._stop_ev.set()

    def _run(self) -> None:
        consecutive_misses = 0
        while not self._stop_ev.is_set():
            res = self._probe_fn()
            if res is None:
                if self._on_gcp is None:
                    # Off-GCP machine (Mac/Linux dev box or test): stop polling immediately.
                    self._on_gcp = False
                    return
                consecutive_misses += 1
                if consecutive_misses >= 10:
                    return
            else:
                self._on_gcp = True
                consecutive_misses = 0
                if res:
                    self.mark_draining(preempted=True)
                    print(
                        "[torad-tpu-serve] GCP Spot preemption notice received! "
                        "Marking /health=503 draining while finishing in-flight requests.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return
            self._stop_ev.wait(self._poll_interval_s)


def build_v3_app(
    scheduler: LiveTPUv3Scheduler,
    tokenizer: Any,
    *,
    model_id: str,
    max_context: int,
    advertised_context: Optional[int] = None,
    api_key: Optional[str] = None,
    boot_bench: Optional[dict[str, Any]] = None,
    default_temperature: float = V3_DEFAULT_TEMPERATURE,
    default_top_p: float = V3_DEFAULT_TOP_P,
    enable_preemption_watcher: bool = True,
    preemption_probe_fn: Optional[Callable[[], Optional[bool]]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    background_warmer: Optional[BackgroundShapeWarmer] = None,
    hang_watchdog: Optional[SchedulerHangWatchdogV3] = None,
    numerical_canary: Optional[NumericalCanaryV3] = None,
) -> FastAPI:
    if hang_watchdog is None:
        hang_watchdog = SchedulerHangWatchdogV3(scheduler, clock_fn=clock_fn)
    else:
        hang_watchdog.bind_scheduler(scheduler)
    attach_watchdog = getattr(scheduler, "attach_watchdog", None)
    if callable(attach_watchdog):
        attach_watchdog(hang_watchdog)
    else:
        try:
            scheduler.hang_watchdog = hang_watchdog
        except (AttributeError, TypeError):
            pass

    offline_batch_spooler = OfflineBatchIdleSpoolerV3(
        spool_dir=(os.environ.get("TORAD_TPU_BATCH_SPOOL_DIR") or None),
        clock=clock_fn,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            hang_watchdog.start()
            yield
        finally:
            await asyncio.to_thread(hang_watchdog.stop)
            if numerical_canary is not None:
                await asyncio.to_thread(numerical_canary.stop)
            if background_warmer is not None:
                await asyncio.to_thread(background_warmer.stop)
            await asyncio.to_thread(offline_batch_spooler.close)

    app = FastAPI(title="torad-tpu-serve v3 (Direct-GGUF 4-Chip TPU v5p-8)", lifespan=lifespan)
    app.state.hang_watchdog = hang_watchdog
    eff_advertised_context = resolve_advertised_context(max_context, advertised_context)
    compaction_self_heals_box = [0]
    activity = _ActivityTracker(clock=clock_fn)
    preempt_watcher = _GCPPreemptionWatcher(
        enabled=enable_preemption_watcher,
        probe_fn=(preemption_probe_fn if preemption_probe_fn is not None else _probe_gcp_preempted_metadata),
    )
    app.state.activity_tracker = activity
    app.state.preemption_watcher = preempt_watcher
    slo_recorder = RollingSLORecorderV3(clock=clock_fn)
    app.state.slo_recorder = slo_recorder
    proactive_compactor = ProactiveCompactionCoordinatorV3(
        advertised_context=eff_advertised_context,
        clock=clock_fn,
    )
    app.state.proactive_compactor = proactive_compactor
    _eng_init = getattr(scheduler, "engine", None)
    app.state.numerical_canary = numerical_canary
    if numerical_canary is not None:
        if numerical_canary.is_idle_fn is None:
            def canary_is_idle() -> bool:
                if bool(hang_watchdog.status()["stalled"]):
                    return False
                scheduler_busy = (
                    len(scheduler._active) > 0
                    or len(scheduler._prefilling) > 0
                    or len(scheduler._pending) > 0
                    or bool(getattr(getattr(scheduler, "_pipeline", None), "has_in_flight", False))
                    or bool(getattr(getattr(scheduler, "_preemptor", None), "paused_sessions", None))
                )
                inflight, idle_s = activity.snapshot(scheduler_busy=scheduler_busy)
                return not scheduler_busy and inflight == 0 and idle_s >= numerical_canary.min_idle_s

            numerical_canary.set_idle_fn(canary_is_idle)
        set_canary_hook = getattr(_eng_init, "set_numerical_canary_hook", None)
        if numerical_canary.enabled and callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
    if _eng_init is not None and getattr(_eng_init, "tokenizer", None) is None:
        try:
            _eng_init.tokenizer = tokenizer
        except Exception:
            pass
    kv_handoff: Optional[DisaggKVHandoffEndpointV3] = None
    if (
        _eng_init is not None
        and getattr(_eng_init, "tiered_kv", None) is not None
        and isinstance(getattr(_eng_init, "prefix_cache", None), TurnAwarePrefixCacheV3)
    ):
        _sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        _mat_fn = getattr(_eng_init, "materialize_handoff_pages", None)
        kv_handoff = DisaggKVHandoffEndpointV3(
            replica_id=os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0"),
            tiered_kv=_eng_init.tiered_kv,
            prefix_cache=_eng_init.prefix_cache,
            hmac_secret=(_sec_raw.encode("utf-8") if _sec_raw else None),
            clock=clock_fn,
            materialize_pages=(_mat_fn if callable(_mat_fn) else None),
        )
    app.state.kv_handoff = kv_handoff
    flight_recorder = ServingFlightRecorderV3(clock=clock_fn)
    app.state.flight_recorder = flight_recorder
    qos_shaper = TenantQoSShaperV3(
        max_slots=max(1, int(getattr(_eng_init, "max_slots", 32) or 32)),
        total_kv_pages=max(1, int(getattr(_eng_init, "global_kv_pages", 1280) or 1280)),
        page_size=BLOCKSPEC_PAGE_SIZE,
        clock=clock_fn,
    )
    app.state.qos_shaper = qos_shaper
    turn_prefetch = SpeculativeTurnPrefetchCoordinatorV3(clock=clock_fn)
    app.state.turn_prefetch = turn_prefetch
    block_deduplicator = IntraSessionBlockDeduplicatorV3(
        enabled=(os.environ.get("TORAD_TPU_DEDUP_BLOCKS", "0") == "1")
    )
    app.state.block_deduplicator = block_deduplicator
    canary_gate = CanaryShadowGateV3(clock=clock_fn)
    app.state.canary_gate = canary_gate
    spot_autoscaler = SpotFleetAutoscalerV3(clock=clock_fn)
    app.state.spot_autoscaler = spot_autoscaler
    hedger_breaker = TailLatencyHedgerAndBreakerV3(clock=clock_fn)
    app.state.hedger_breaker = hedger_breaker
    quota_ledger = TenantCostLedgerV3(clock=clock_fn)
    app.state.quota_ledger = quota_ledger
    alert_evaluator = StatefulFleetAlertEvaluatorV3()
    app.state.alert_evaluator = alert_evaluator
    prompt_cache_savings = PromptCacheSavingsLedgerV3()
    app.state.prompt_cache_savings = prompt_cache_savings
    kv_topology_inspector = KVCacheTopologyInspectorV3(clock=clock_fn)
    app.state.kv_topology_inspector = kv_topology_inspector
    pretokenization_guard = PreTokenizationContextGuardV3(max_context=max_context)
    app.state.pretokenization_guard = pretokenization_guard
    tool_loop_breaker = AgentToolLoopBreakerV3()
    app.state.tool_loop_breaker = tool_loop_breaker
    think_time_predictor = AgentThinkTimePredictorV3(clock=clock_fn)
    app.state.think_time_predictor = think_time_predictor
    app.state.offline_batch_spooler = offline_batch_spooler
    anthropic_batches_adapter = AnthropicMessageBatchesAdapterV3(offline_batch_spooler)
    app.state.anthropic_batches_adapter = anthropic_batches_adapter
    fork_coordinator = ParallelSampleForkCoordinatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
    app.state.fork_coordinator = fork_coordinator
    responses_bridge = StatefulResponsesBridgeV3(clock=clock_fn)
    app.state.responses_bridge = responses_bridge
    kv_page_directory = FleetKVPageDirectoryV3(clock=clock_fn, wall_clock=time.time)
    app.state.kv_page_directory = kv_page_directory
    kv_digest_epoch_box = [0]
    anthropic_cache_planner = AnthropicCacheBreakpointPlannerV3()
    app.state.anthropic_cache_planner = anthropic_cache_planner
    count_tokens_planner = AnthropicCountTokensPlannerV3(clock=clock_fn)
    app.state.count_tokens_planner = count_tokens_planner
    spot_evacuator = SpotPreemptionEvacuatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
    app.state.spot_evacuator = spot_evacuator
    idempotency_registry = IdempotencySingleflightRegistryV3(clock=clock_fn)
    app.state.idempotency_registry = idempotency_registry
    _sig_sec = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or None
    thinking_signature_codec = ThinkingBlockSignatureCodecV3(secret_key=_sig_sec)
    app.state.thinking_signature_codec = thinking_signature_codec
    tool_call_healer = DeterministicToolCallHealerV3()
    app.state.tool_call_healer = tool_call_healer
    qos_admission_queue = StarvationFreeQoSAdmissionQueueV3(clock=clock_fn)
    app.state.qos_admission_queue = qos_admission_queue
    legacy_completions_bridge = LegacyCompletionsAndFIMBridgeV3()
    app.state.legacy_completions_bridge = legacy_completions_bridge
    tool_choice_governor = ToolChoiceAndParallelGovernorV3()
    app.state.tool_choice_governor = tool_choice_governor
    rate_limiter = MultiDimensionalRateLimiterV3(clock=clock_fn, wall_clock=time.time)
    app.state.rate_limiter = rate_limiter
    _enforce_rate_limits = os.environ.get("TORAD_TPU_ENFORCE_RATE_LIMITS", "0").strip() == "1"
    message_canonicalizer = ProtocolMessageCanonicalizerV3()
    app.state.message_canonicalizer = message_canonicalizer
    response_format_coordinator = ResponseFormatAndJSONCoordinatorV3()
    app.state.response_format_coordinator = response_format_coordinator
    sse_coalescer_policy = AdaptiveSSECoalescerPolicyV3(clock=clock_fn)
    app.state.sse_coalescer_policy = sse_coalescer_policy
    _tok_vocab_n = 0
    try:
        _vs_fn = getattr(tokenizer, "get_vocab_size", None)
        if callable(_vs_fn):
            _tok_vocab_n = int(_vs_fn())
        else:
            _gv_fn = getattr(tokenizer, "get_vocab", None)
            if callable(_gv_fn):
                _tok_vocab_n = len(_gv_fn())
    except Exception:
        _tok_vocab_n = 0
    _allow_early_pretoken_400 = _tok_vocab_n >= 200_000
    sse_coalesce_Counter = [0]

    @app.get("/health")
    async def health():
        eng = scheduler.engine
        scheduler_alive = bool(scheduler._thread.is_alive())
        wd_status = hang_watchdog.status()
        watchdog_stalled = bool(wd_status["stalled"])
        watchdog_healthy = bool(wd_status["healthy"]) and scheduler_alive
        m_gib = 0.0
        # A readiness failure should not depend on a call into a hung TPU runtime.
        if scheduler_alive and not watchdog_stalled:
            try:
                m_stats = eng.devices[0].memory_stats() or {}
                m_gib = m_stats.get("bytes_in_use", 0) / 1024**3
            except Exception:
                pass
        n_active = len(scheduler._active)
        n_prefill = len(scheduler._prefilling)
        n_pending = len(scheduler._pending)
        inflight, idle_s = activity.snapshot(
            scheduler_busy=(n_active > 0 or n_prefill > 0 or n_pending > 0)
        )
        draining = preempt_watcher.draining
        preempted = preempt_watcher.preempted
        canary_healthy = numerical_canary is None or bool(numerical_canary.healthy)
        if watchdog_stalled:
            health_status = "stalled"
        elif draining:
            health_status = "draining"
        elif not scheduler_alive or not canary_healthy:
            health_status = "unhealthy"
        else:
            health_status = "ok"
        payload = {
            "status": health_status,
            "canary_healthy": canary_healthy,
            "mode": "tpu_v5p_direct_gguf_v3",
            "model_id": model_id,
            "num_chips": eng.num_chips,
            "dspark_enabled": scheduler.use_dspark,
            "stochastic_dspark": bool(getattr(eng, "supports_stochastic_dspark", False)),
            "default_temperature": default_temperature,
            "default_top_p": default_top_p,
            "active_decode_sessions": n_active,
            "prefilling_sessions": n_prefill,
            "pending_requests": n_pending,
            "inflight_requests": inflight,
            "idle_seconds": idle_s,
            "draining": draining,
            "preempted": preempted,
            "scheduler_alive": scheduler_alive,
            "watchdog_healthy": watchdog_healthy,
            "watchdog_stalled": watchdog_stalled,
            "watchdog_phase": wd_status["phase"],
            "watchdog_stall_seconds": wd_status["stall_seconds"],
            "max_context": max_context,
            "chip0_hbm_gib": round(m_gib, 2),
        }
        if background_warmer is not None:
            payload["warmup_stage"] = background_warmer.status()["stage"]
        if not canary_healthy and numerical_canary is not None:
            payload["numerical_canary"] = numerical_canary.status()
        if draining or watchdog_stalled or not scheduler_alive or not canary_healthy:
            return JSONResponse(status_code=503, content=payload)
        return payload

    turn_token_cache = TurnTranscriptTokenCache()
    auto_pin_detector = AutoSystemPrefixDetectorV3(
        tokenizer,
        min_prefix_tokens=int(os.environ.get("TORAD_TPU_AUTOPIN_MIN_TOKENS", "512")),
        min_occurrences=int(os.environ.get("TORAD_TPU_AUTOPIN_MIN_OCCURRENCES", "3")),
        max_auto_pins=int(os.environ.get("TORAD_TPU_AUTOPIN_MAX_PINS", "8")),
    )
    app.state.auto_pin_detector = auto_pin_detector
    _end_sampling_tid: Optional[int] = None
    _vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(_vocab_fn):
        try:
            _voc = _vocab_fn()
            if isinstance(_voc, dict) and END_SAMPLING in _voc:
                _end_sampling_tid = int(_voc[END_SAMPLING])
        except Exception:
            _end_sampling_tid = None

    @app.get("/metrics")
    async def metrics():
        eng = scheduler.engine
        ds_steps = int(getattr(eng, "dspark_steps", 0))
        ds_acc = int(getattr(eng, "dspark_accepted_total", 0))
        avg_acc = (ds_acc / ds_steps) if ds_steps > 0 else 0.0
        pc_stats = eng.prefix_cache_stats() if hasattr(eng, "prefix_cache_stats") else {"enabled": False}
        n_active = len(scheduler._active)
        n_prefill = len(scheduler._prefilling)
        n_pending = len(scheduler._pending)
        inflight, idle_s = activity.snapshot(
            scheduler_busy=(n_active > 0 or n_prefill > 0 or n_pending > 0)
        )
        out_metrics: dict[str, Any] = {
            "model_id": model_id,
            "total_prefill_tokens": int(getattr(eng, "total_prefill_tokens", 0)),
            "total_decode_tokens": int(getattr(eng, "total_decode_tokens", 0)),
            "dspark_steps": ds_steps,
            "dspark_avg_accepted_per_step": round(avg_acc, 3),
            "prefix_cache": pc_stats,
            "turn_token_cache": turn_token_cache.stats(),
            "auto_pin": {
                "pinned_count": len(auto_pin_detector.pinned),
                "tracked_prefixes": len(auto_pin_detector.occurrences),
            },
            "active_decode_sessions": n_active,
            "prefilling_sessions": n_prefill,
            "pending_requests": n_pending,
            "inflight_requests": inflight,
            "idle_seconds": idle_s,
            "draining": preempt_watcher.draining,
            "preempted": preempt_watcher.preempted,
            "boot_benchmark": boot_bench or {},
        }
        out_metrics["hang_watchdog"] = hang_watchdog.status()
        if background_warmer is not None:
            out_metrics["warmup"] = background_warmer.status()
        preempt_fn = getattr(scheduler, "preemption_stats", None)
        if callable(preempt_fn):
            out_metrics["live_preemption"] = preempt_fn()
        storm_fn = getattr(scheduler, "prefill_storm_stats", None)
        if callable(storm_fn):
            out_metrics["prefill_storm_guard"] = storm_fn()
        pld_fn = getattr(eng, "pld_stats", None)
        if callable(pld_fn):
            out_metrics["pld_drafter"] = pld_fn()
        out_metrics["max_context"] = max_context
        out_metrics["advertised_context"] = eff_advertised_context
        out_metrics["compaction_self_heals"] = compaction_self_heals_box[0]
        out_metrics["proactive_compaction"] = proactive_compactor.stats()
        out_metrics["qos_shaper"] = qos_shaper.stats()
        out_metrics["flight_recorder"] = flight_recorder.stats()
        out_metrics["turn_prefetch"] = turn_prefetch.stats()
        out_metrics["block_dedup"] = block_deduplicator.stats()
        out_metrics["canary_gate"] = canary_gate.stats()
        out_metrics["numerical_canary"] = (
            numerical_canary.status() if numerical_canary is not None
            else {"enabled": False, "healthy": True}
        )
        out_metrics["spot_autoscaler"] = spot_autoscaler.stats()
        out_metrics["hedger_breaker"] = hedger_breaker.stats()
        out_metrics["quota_ledger"] = quota_ledger.stats()
        out_metrics["prompt_cache_savings"] = prompt_cache_savings.stats()
        out_metrics["pretokenization_guard"] = pretokenization_guard.stats()
        out_metrics["tool_loop_breaker"] = tool_loop_breaker.stats()
        out_metrics["think_time_predictor"] = think_time_predictor.stats()
        out_metrics["offline_batches"] = offline_batch_spooler.stats()
        out_metrics["responses_bridge"] = responses_bridge.stats()
        out_metrics["kv_page_directory"] = kv_page_directory.stats()
        out_metrics["count_tokens_planner"] = count_tokens_planner.stats()
        out_metrics["spot_evacuator"] = spot_evacuator.stats()
        out_metrics["idempotency"] = idempotency_registry.stats()
        out_metrics["thinking_signatures"] = thinking_signature_codec.stats()
        out_metrics["tool_call_healer"] = tool_call_healer.stats()
        out_metrics["qos_admission_queue"] = qos_admission_queue.stats()
        out_metrics["tool_choice_governor"] = tool_choice_governor.stats()
        out_metrics["rate_limiter"] = rate_limiter.stats()
        out_metrics["message_canonicalizer"] = message_canonicalizer.stats()
        out_metrics["response_format"] = response_format_coordinator.stats()
        out_metrics["sse_coalescer_policy"] = sse_coalescer_policy.stats()
        draft_arb = getattr(eng, "draft_arbitrator", None)
        if draft_arb is not None:
            out_metrics["draft_arbitrator"] = draft_arb.stats()
        quest_cal = getattr(eng, "quest_budget_calibrator", None)
        if quest_cal is not None:
            out_metrics["quest_budget_calibrator"] = quest_cal.stats()
        kv_prec = getattr(eng, "kv_precision_router", None)
        if kv_prec is not None:
            out_metrics["kv_precision_router"] = kv_prec.stats()
        ici_mon = getattr(eng, "ici_straggler_monitor", None)
        if ici_mon is not None:
            out_metrics["ici_straggler"] = ici_mon.stats()
        warm_prio = getattr(eng, "warmup_prioritizer", None)
        if warm_prio is not None:
            out_metrics["warmup_prioritizer"] = warm_prio.stats()
        kv_scrub = getattr(eng, "kv_page_scrubber", None)
        if kv_scrub is not None:
            out_metrics["kv_page_scrubber"] = kv_scrub.stats()
        out_metrics["sse_coalesced_deltas"] = sse_coalesce_Counter[0]
        pf_plan_fn = getattr(scheduler, "prefill_planner_stats", None)
        if callable(pf_plan_fn):
            out_metrics["prefill_planner"] = pf_plan_fn()
        rep_fn = getattr(scheduler, "prefix_replayer_stats", None)
        if callable(rep_fn):
            out_metrics["prefix_replayer"] = rep_fn()
        disc_fn = getattr(scheduler, "disconnect_reclaimer_stats", None)
        if callable(disc_fn):
            out_metrics["disconnect_reclaimer"] = disc_fn()
        cl_gov_fn = getattr(scheduler, "closed_loop_governor_stats", None)
        if callable(cl_gov_fn):
            out_metrics["closed_loop_governor"] = cl_gov_fn()
        mem_gov = getattr(eng, "memory_governor", None)
        if mem_gov is not None and hasattr(mem_gov, "stats"):
            out_metrics["memory_governor"] = mem_gov.stats()
        warm_aud = getattr(eng, "warmup_auditor", None)
        if warm_aud is not None and hasattr(warm_aud, "coverage_report"):
            out_metrics["warmup_auditor"] = warm_aud.coverage_report()
        if kv_handoff is not None:
            out_metrics["kv_handoff"] = kv_handoff.stats()
        out_metrics["slo"] = slo_recorder.snapshot()
        return out_metrics

    @app.get("/internal/canary/status")
    async def canary_status(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return canary_gate.stats()

    @app.get("/internal/warm-state/export")
    async def warm_state_export(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        eng_curr = getattr(scheduler, "engine", None)
        raw = await asyncio.to_thread(
            CrossUpgradeWarmStateBundleV3.export_bytes,
            auto_pin_detector=auto_pin_detector,
            turn_token_cache=turn_token_cache,
            repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
            hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
        )
        return Response(content=raw, media_type="application/octet-stream")

    @app.post("/internal/warm-state/import")
    async def warm_state_import(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        raw = await request.body()
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        eng_curr = getattr(scheduler, "engine", None)
        try:
            summary = await asyncio.to_thread(
                CrossUpgradeWarmStateBundleV3.import_bytes,
                raw,
                auto_pin_detector=auto_pin_detector,
                turn_token_cache=turn_token_cache,
                repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
                hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
            )
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        replayer = getattr(scheduler, "_prefix_replayer", None)
        if replayer is not None and summary.replay_pin_queue:
            replayer.enqueue_batch(summary.replay_pin_queue)
        enqueue_pin_fn = getattr(scheduler, "enqueue_auto_pin", None)
        if callable(enqueue_pin_fn):
            for pin_name, pin_toks in summary.replay_pin_queue:
                enqueue_pin_fn(list(pin_toks), name=pin_name)
        return {
            "pins_restored": summary.pins_restored,
            "turn_entries_restored": summary.turn_entries_restored,
            "tenant_spans_restored": summary.tenant_spans_restored,
            "total_tokens_restored": summary.total_tokens_restored,
            "queued_for_replay": len(summary.replay_pin_queue),
        }

    @app.get("/internal/flight-recorder/bundle")
    async def flight_recorder_bundle(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = scheduler.engine
        pc_stats = eng.prefix_cache_stats() if hasattr(eng, "prefix_cache_stats") else None
        raw = flight_recorder.export_incident_bundle(
            prefix_cache_stats=pc_stats,
            slo_snapshot=slo_recorder.snapshot(),
            hbm_free_pages=(len(eng._free_pages) if hasattr(eng, "_free_pages") else None),
            hbm_total_pages=getattr(eng, "global_kv_pages", None),
        )
        return Response(content=raw, media_type="application/json")

    @app.get("/metrics/prometheus")
    async def metrics_prometheus():
        eng = getattr(scheduler, "engine", None)
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        moe_an = getattr(eng, "moe_load_analyzer", None) if eng is not None else None
        cl_gov_fn = getattr(scheduler, "closed_loop_governor_stats", None)
        comp_prom = render_engine_component_gauges(
            dspark_stats=(ds_guard.stats() if ds_guard is not None else None),
            moe_stats=(moe_an.stats() if moe_an is not None else None),
            governor_stats=(cl_gov_fn() if callable(cl_gov_fn) else None),
            hedger_stats=hedger_breaker.stats(),
        )
        return PlainTextResponse(
            slo_recorder.render_prometheus() + quota_ledger.render_prometheus() + comp_prom,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/internal/alerts")
    async def internal_alerts(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        slo_snap = slo_recorder.snapshot()
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        ds_drift = bool(ds_guard.stats().get("global_drift_alert", False)) if ds_guard is not None else False
        total_p = int(getattr(eng, "global_kv_pages", 0) or 0)
        free_p = len(getattr(eng, "_free_pages", ()) or ())
        hbm_util = ((total_p - free_p) / total_p) if total_p > 0 else 0.0
        canary_ok = 1.0 if (numerical_canary is None or bool(numerical_canary.healthy)) else 0.0
        hb_reps = hedger_breaker.stats().get("replicas", {})
        open_circ = sum(1 for r in hb_reps.values() if isinstance(r, dict) and r.get("state") == "open")
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0")
        transitions = alert_evaluator.evaluate_replica(
            rep_id,
            {
                "itl_p95_ms": float((slo_snap.get("max_itl_ms") or {}).get("p95", 0.0)),
                "ttft_p95_ms": float((slo_snap.get("ttft_ms") or {}).get("p95", 0.0)),
                "hbm_utilization": hbm_util,
                "dspark_drift_alert": (1.0 if ds_drift else 0.0),
                "canary_healthy": canary_ok,
                "open_circuits": float(open_circ),
            },
        )
        return {
            "replica_id": rep_id,
            "transitions": [a.__dict__ for a in transitions],
            "active_alerts": [a.__dict__ for a in alert_evaluator.active_alerts()],
        }

    @app.get("/internal/kv-topology")
    async def internal_kv_topology(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        sess_map = getattr(eng, "sessions", None) or {}
        pt_snap = {sid: tuple(s.page_table) for sid, s in list(sess_map.items())}
        report = kv_topology_inspector.inspect(
            prefix_cache=pc,
            tiered_kv=tkv,
            active_session_page_tables=pt_snap,
        )
        if request.query_params.get("format") == "markdown":
            return PlainTextResponse(format_topology_markdown(report))
        return asdict(report)

    @app.post("/v1/batches")
    async def create_offline_batch(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        ctype = (request.headers.get("content-type") or "").lower()
        batch_id: Optional[str] = None
        if "application/json" in ctype and "jsonl" not in ctype:
            body, body_err = await _parse_json_body(request, anthropic=False)
            if body_err is not None or body is None:
                return body_err
            raw_jsonl = body.get("jsonl")
            if not isinstance(raw_jsonl, str):
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": "jsonl field must be a string"}},
                )
            raw_bid = body.get("batch_id")
            if raw_bid is not None:
                batch_id = str(raw_bid)
        else:
            raw_bytes = await request.body()
            raw_jsonl = raw_bytes.decode("utf-8", errors="replace")
            batch_id = request.query_params.get("batch_id")
        try:
            summary = await asyncio.to_thread(
                offline_batch_spooler.submit_jsonl_batch, raw_jsonl, batch_id=batch_id
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        return asdict(summary)

    @app.post("/v1/batches/{batch_id}/cancel")
    async def cancel_offline_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            summary = await asyncio.to_thread(offline_batch_spooler.cancel_batch, batch_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return asdict(summary)

    @app.get("/v1/batches/{batch_id}/results")
    async def export_offline_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(offline_batch_spooler.export_results_jsonl, batch_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-ndjson")

    @app.post("/v1/messages/batches")
    async def create_anthropic_message_batch(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        try:
            return await asyncio.to_thread(anthropic_batches_adapter.submit_message_batch, body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
            )

    @app.get("/v1/messages/batches/{batch_id}")
    async def get_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(anthropic_batches_adapter.get_message_batch, batch_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.post("/v1/messages/batches/{batch_id}/cancel")
    async def cancel_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(anthropic_batches_adapter.cancel_message_batch, batch_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.get("/v1/messages/batches/{batch_id}/results")
    async def export_anthropic_message_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(
                anthropic_batches_adapter.export_message_batch_results_jsonl, batch_id
            )
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-jsonl")

    @app.get("/internal/kv-directory/digest")
    async def export_kv_directory_digest(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        hashes: set[bytes | str] = set()
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        if pc is not None and hasattr(pc, "_lock") and hasattr(pc, "_entries"):
            with pc._lock:
                hashes.update(pc._entries.keys())
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        if tkv is not None and hasattr(tkv, "_lock") and hasattr(tkv, "_entries"):
            with tkv._lock:
                hashes.update(tkv._entries.keys())
        kv_digest_epoch_box[0] += 1
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0")
        digest = ReplicaKVDigestV3.from_page_hashes(
            rep_id,
            hashes,
            epoch=kv_digest_epoch_box[0],
            tier_mask=("hbm+ddr5" if tkv is not None else "hbm"),
        )
        return digest.to_dict()

    @app.post("/internal/kv-directory/ingest")
    async def ingest_kv_directory_digest(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        try:
            digest = ReplicaKVDigestV3.from_dict(body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        accepted = kv_page_directory.ingest_digest(digest)
        return {"accepted": accepted, "replica_id": digest.replica_id, "epoch": digest.epoch}

    @app.post("/internal/kv-handoff/negotiate")
    async def kv_handoff_negotiate(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        raw_hashes = body.get("page_hashes")
        if not isinstance(raw_hashes, list):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "page_hashes must be a list of hex strings"}},
            )
        try:
            cand = [bytes.fromhex(str(h)) for h in raw_hashes]
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid hex page hash: {exc}"}},
            )
        missing = kv_handoff.filter_missing_page_hashes(cand)
        return {"missing_page_hashes": [h.hex() for h in missing]}

    @app.post("/internal/kv-handoff/import")
    async def kv_handoff_import(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        raw_bundle = await request.body()
        try:
            res = await asyncio.to_thread(kv_handoff.import_handoff_bundle, raw_bundle)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except (ValueError, RuntimeError) as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        return res

    @app.get("/v1/models")
    async def list_models(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "torad-labs",
                    "context_window": eff_advertised_context,
                }
            ],
        }

    sse_heartbeat_s = float(os.environ.get("TORAD_TPU_SSE_HEARTBEAT_S", "15.0"))

    async def _parse_json_body(
        request: Request, *, anthropic: bool = False
    ) -> tuple[Optional[dict[str, Any]], Optional[JSONResponse]]:
        try:
            body = await request.json()
        except Exception as exc:
            err = (
                {"error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}}
                if anthropic
                else {"error": {"message": f"Invalid JSON body: {exc}"}}
            )
            return None, JSONResponse(status_code=400, content=err)
        if not isinstance(body, dict):
            err = (
                {"error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}}
                if anthropic
                else {"error": {"message": "Request body must be a JSON object"}}
            )
            return None, JSONResponse(status_code=400, content=err)
        return body, None

    def _scheduler_is_alive() -> bool:
        th = getattr(scheduler, "_thread", None)
        return True if th is None else bool(th.is_alive())

    def _maybe_coalesce_ready_backlog(
        first_item: dict[str, Any],
        out_q: Any,
        seen_first_box: list[bool],
    ) -> dict[str, Any]:
        if first_item.get("done") or "error" in first_item or first_item.get("tool_calls"):
            return first_item
        if not seen_first_box[0]:
            seen_first_box[0] = True
            return first_item
        aq = getattr(out_q, "_aq", None)
        raw_dq = getattr(aq, "_queue", None) if (aq is not None and getattr(out_q, "_async_active", False)) else None
        if raw_dq is None or len(raw_dq) < 2:
            return first_item
        merged = first_item
        for _ in range(7):
            if not raw_dq:
                break
            nxt = raw_dq[0]
            if not isinstance(nxt, dict) or nxt.get("done") or "error" in nxt or nxt.get("tool_calls"):
                break
            if "\n" in (merged.get("content") or ""):
                break
            try:
                cand = merge_stream_delta_dicts(merged, nxt)
            except ValueError:
                break
            aq.get_nowait()
            merged = cand
            sse_coalesce_Counter[0] += 1
        return merged

    def _maybe_observe_autopin(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        out_toks: list[int],
    ) -> None:
        try:
            cand = auto_pin_detector.observe(
                messages,
                tools=tools,
                prompt_tokens=out_toks,
                reasoning_effort=reasoning_effort,
            )
            if cand is None:
                return
            enqueue_fn = getattr(scheduler, "enqueue_auto_pin", None)
            if callable(enqueue_fn):
                enqueue_fn(list(cand.token_ids), name=cand.name)
                return
            eng_pc = getattr(getattr(scheduler, "engine", None), "prefix_cache", None)
            if isinstance(eng_pc, TurnAwarePrefixCacheV3):
                ps = eng_pc.page_size
                aligned_n = (len(cand.token_ids) // ps) * ps
                if aligned_n >= ps:
                    try:
                        eng_pc.pin_prefix(cand.token_ids[:aligned_n], name=cand.name)
                    except KeyError:
                        auto_pin_detector.unmark_pinned(cand.prefix_hash)
        except Exception:
            pass

    def _render_and_encode(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
    ) -> list[int]:
        if _end_sampling_tid is not None:
            out_toks = turn_token_cache.encode_with_continuity(
                tokenizer, messages, tools=tools, reasoning_effort=reasoning_effort
            )
        else:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            toks = tokenizer.encode(prompt_str, add_special_tokens=False).ids
            out_toks = list(toks) if toks else [0]
        _maybe_observe_autopin(messages, tools, reasoning_effort, out_toks)
        return out_toks

    def _render_and_encode_guarded(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
    ) -> Tuple[list[dict[str, Any]], list[int]]:
        """Encode prompt; accelerate /compact with prewarmed checkpoints and self-heal overruns."""
        eff_messages = messages
        is_compact = is_compaction_request(messages)
        if is_compact:
            try:
                accel = proactive_compactor.accelerate_compaction_request(
                    messages,
                    encode_fn=lambda ms: _render_and_encode(list(ms), tools, reasoning_effort),
                )
                if accel.accelerated:
                    eff_messages = accel.messages
            except Exception:
                eff_messages = messages
        elif len(messages) >= 4:
            try:
                dedup = block_deduplicator.deduplicate_messages(messages)
                if dedup.deduped:
                    eff_messages = dedup.messages
            except Exception:
                eff_messages = messages
        fit = fit_compaction_messages_to_budget(
            eff_messages,
            encode_fn=lambda ms: _render_and_encode(list(ms), tools, reasoning_effort),
            max_context=max_context,
        )
        if fit.trimmed_messages > 0:
            compaction_self_heals_box[0] += 1
            try:
                flight_recorder.record(
                    "compaction_guard",
                    overrun_trim=True,
                    trimmed_messages=int(fit.trimmed_messages),
                    trimmed_tokens=max(0, int(fit.original_tokens) - len(fit.prompt_tokens)),
                    action="overrun_trim",
                    reason="overrun",
                )
            except Exception:
                pass
            print(
                f"[torad-tpu-serve] Self-healed compaction overflow: trimmed {fit.trimmed_messages} "
                f"oldest messages ({fit.original_tokens:,} -> {len(fit.prompt_tokens):,} tokens, "
                f"max_context={max_context:,})",
                file=sys.stderr,
                flush=True,
            )
        elif not is_compact:
            try:
                proactive_compactor.maybe_plan_prewarm(
                    fit.messages, prompt_tokens=len(fit.prompt_tokens)
                )
            except Exception:
                pass
        return fit.messages, fit.prompt_tokens

    def _maybe_record_turn_tokens(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        prompt_tokens: list[int],
        reason_parts: list[str],
        content_parts: list[str],
        tool_calls: list[dict[str, Any]],
        finish_reason: str,
        gen_before_eos: Any,
        stopped_tid: Any = None,
    ) -> None:
        if (
            _end_sampling_tid is None
            or gen_before_eos is None
            or finish_reason not in ("stop", "tool_calls")
            or (stopped_tid is not None and int(stopped_tid) != _end_sampling_tid)
        ):
            return
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
        }
        if reason_parts:
            assistant_msg["reasoning_content"] = "".join(reason_parts)
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
            ]
        turn_token_cache.record_completed_turn(
            messages,
            assistant_msg,
            prompt_tokens,
            gen_before_eos,
            _end_sampling_tid,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        stream = bool(body.get("stream", False))
        try:
            idem_key_c = idempotency_registry.extract_idempotency_key(request.headers)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        raw_messages_c = body.get("messages")
        if raw_messages_c is None:
            raw_messages_c = []
        rf_plan_c = None
        if body.get("response_format") is not None:
            try:
                rf_plan_c = response_format_coordinator.resolve_openai_chat(body.get("response_format"))
            except (ResponseFormatValidationError, ValueError) as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": str(exc)}},
                )
        try:
            canon_c = message_canonicalizer.canonicalize_openai_messages(raw_messages_c)
        except (UnsupportedModalityError, ValueError) as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        messages = list(canon_c.messages)
        if rf_plan_c is not None and rf_plan_c.system_instruction_hint:
            if messages and messages[0].get("role") == "system":
                messages[0] = {
                    **messages[0],
                    "content": f"{messages[0].get('content') or ''}\n\n{rf_plan_c.system_instruction_hint}".strip(),
                }
            else:
                messages.insert(0, {"role": "system", "content": rf_plan_c.system_instruction_hint})
        tools = body.get("tools")
        tc_plan_c = None
        if body.get("tool_choice") is not None or body.get("parallel_tool_calls") is not None:
            try:
                tc_plan_c = tool_choice_governor.resolve_openai_chat(
                    tools,
                    body.get("tool_choice"),
                    parallel_tool_calls=(
                        True if body.get("parallel_tool_calls") is None else body.get("parallel_tool_calls")
                    ),
                )
            except (ToolChoiceConstraintError, ValueError) as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": str(exc)}},
                )
            tools = list(tc_plan_c.effective_tools) if tc_plan_c.effective_tools else None
        reasoning_effort = body.get("reasoning_effort") or (body.get("thinking") or {}).get("effort")
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        try:
            parsed_sampling = parse_request_sampling_params(
                body,
                default_temperature=default_temperature,
                default_top_p=default_top_p,
                vocab_size=max(_tok_vocab_n, 201_088),
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        temperature = parsed_sampling.temperature
        top_p = parsed_sampling.top_p
        raw_stop = body.get("stop")
        stop_strings = (
            (raw_stop,)
            if isinstance(raw_stop, str)
            else tuple(str(s) for s in raw_stop)
            if isinstance(raw_stop, list)
            else ()
        )

        pre_est = pretokenization_guard.estimate(messages, tools=tools)
        if _allow_early_pretoken_400 and pre_est.guaranteed_over_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": pre_est.strict_lower_bound_tokens,
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your messages require at least {pre_est.strict_lower_bound_tokens} tokens "
                            f"(prompt is too long: >= {pre_est.strict_lower_bound_tokens} tokens > {max_prompt} maximum)."
                        ),
                    }
                },
            )

        # Offload large prompt rendering + BPE encoding off the asyncio event loop so 294K-320K prompts
        # never stall concurrent SSE token streams under 20-30 active sessions.
        messages, prompt_tokens = await asyncio.to_thread(
            _render_and_encode_guarded, messages, tools, reasoning_effort
        )
        if not pre_est.is_compaction:
            pretokenization_guard.observe_actual_encoding(pre_est, len(prompt_tokens))
        if len(prompt_tokens) >= max_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": len(prompt_tokens),
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your messages resulted in {len(prompt_tokens)} tokens "
                            f"(prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum)."
                        ),
                    }
                },
            )

        loop = asyncio.get_running_loop()
        cancel_ev = threading.Event()
        tenant_id, qos_tier = classify_qos_tier(request.headers, body)
        rl_res_id_c: Optional[str] = None
        rl_headers_c: Optional[dict[str, str]] = None
        if _enforce_rate_limits or (tenant_id in rate_limiter._overrides):
            rl_dec_c = rate_limiter.check_and_reserve(
                tenant_id,
                qos_tier=qos_tier,
                uncached_input_tokens=len(prompt_tokens),
                cached_input_tokens=0,
                reserved_output_tokens=min(max(1, max_tokens), 1024),
            )
            rl_headers_c = rate_limiter.format_openai_headers(rl_dec_c)
            if not rl_dec_c.allowed:
                return JSONResponse(
                    status_code=429,
                    headers=rl_headers_c,
                    content={
                        "error": {
                            "type": "rate_limit_error",
                            "code": "rate_limit_exceeded",
                            "message": f"Rate limit exceeded on {rl_dec_c.limiting_dimension}; retry after {rl_headers_c.get('Retry-After', '1')}s.",
                        }
                    },
                )
            rl_res_id_c = rl_dec_c.reservation_id
        idem_scope_c: Optional[str] = None
        if idem_key_c is not None:
            idem_acq_c = idempotency_registry.begin(
                tenant_id, idem_key_c, endpoint="/v1/chat/completions", body=body, is_stream=stream
            )
            if idem_acq_c.action == "conflict_payload_mismatch":
                return JSONResponse(
                    status_code=422,
                    content={"error": {"type": "idempotency_error", "message": "Idempotency-Key reused with different request payload"}},
                )
            if idem_acq_c.action == "conflict_stream_in_flight":
                return JSONResponse(
                    status_code=409,
                    content={"error": {"type": "idempotency_error", "message": "Streaming request with this Idempotency-Key is already in flight"}},
                )
            if idem_acq_c.action == "replayed_cached" and idem_acq_c.cached_response_bytes is not None:
                return Response(
                    content=idem_acq_c.cached_response_bytes,
                    status_code=idem_acq_c.cached_status_code or 200,
                    headers=idem_acq_c.cached_headers,
                )
            if idem_acq_c.action == "follower_await":
                waited_c = await asyncio.to_thread(
                    idempotency_registry.wait_for_leader, idem_acq_c.scoped_key_hash
                )
                if waited_c is not None and waited_c.cached_response_bytes is not None:
                    return Response(
                        content=waited_c.cached_response_bytes,
                        status_code=waited_c.cached_status_code or 200,
                        headers=waited_c.cached_headers,
                    )
                return JSONResponse(
                    status_code=409,
                    content={"error": {"type": "idempotency_error", "message": "Concurrent leader execution aborted; retry request"}},
                )
            if idem_acq_c.action == "leader_execute":
                idem_scope_c = idem_acq_c.scoped_key_hash
        activity.enter()
        slo_span = _SLOSpan(
            tenant_id,
            slo_recorder,
            clock_fn,
            flight_recorder=flight_recorder,
            qos_shaper=qos_shaper,
            quota_ledger=quota_ledger,
            prompt_cache_savings=prompt_cache_savings,
            qos_tier=qos_tier,
        )
        req_id, out_q = scheduler.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            cancelled=cancel_ev,
            tenant_id=tenant_id,
        )
        slo_span.bind_request(req_id, len(prompt_tokens))
        created = int(time.time())

        if stream:
            async def _sse_gen() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                seen_first_oai = [False]
                s_reason: list[str] = []
                s_content: list[str] = []
                s_tcs: list[dict[str, Any]] = []
                try:
                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                yield f"data: {json.dumps({'error': {'message': 'Scheduler thread stopped unexpectedly'}})}\n\n".encode("utf-8")
                                break
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None:
                            break
                        item = _maybe_coalesce_ready_backlog(item, out_q, seen_first_oai)
                        if "error" in item:
                            yield f"data: {json.dumps({'error': {'message': item['error']}})}\n\n".encode("utf-8")
                            break
                        if item.get("done"):
                            _maybe_record_turn_tokens(
                                messages,
                                tools,
                                reasoning_effort,
                                prompt_tokens,
                                s_reason,
                                s_content,
                                s_tcs,
                                item["finish_reason"],
                                item.get("generated_tokens_before_eos"),
                                item.get("stopped_token_id"),
                            )
                            cached_n = int(item.get("cached_tokens", 0))
                            slo_span.finish(
                                prompt_tokens=item["prompt_tokens"],
                                cached_tokens=cached_n,
                                completion_tokens=item["completion_tokens"],
                                finish_reason=item["finish_reason"],
                            )
                            fin = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": item["prompt_tokens"],
                                    "completion_tokens": item["completion_tokens"],
                                    "total_tokens": item["prompt_tokens"] + item["completion_tokens"],
                                    "prompt_tokens_details": {"cached_tokens": cached_n},
                                },
                            }
                            yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n".encode("utf-8")
                            continue
                        slo_span.on_chunk()
                        if item.get("tool_calls"):
                            s_tcs.extend(item["tool_calls"])
                        delta_obj: dict[str, Any] = {}
                        if item.get("reasoning"):
                            s_reason.append(item["reasoning"])
                            delta_obj["reasoning_content"] = item["reasoning"]
                        if item.get("content"):
                            s_content.append(item["content"])
                            delta_obj["content"] = item["content"]
                        stream_tcs = item.get("tool_call_deltas")
                        if stream_tcs:
                            delta_obj["tool_calls"] = stream_tcs
                        elif "tool_call_deltas" not in item and item.get("tool_calls"):
                            delta_obj["tool_calls"] = item["tool_calls"]
                        if delta_obj:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                finally:
                    if idem_scope_c is not None:
                        idempotency_registry.abort_inflight(idem_scope_c)
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    cancel_ev.set()
                    slo_span.release()
                    activity.exit()

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish_reason = "stop"
        prompt_n = len(prompt_tokens)
        cached_n = 0
        comp_n = 0
        gen_before_eos: Any = None
        stopped_tid_c: Optional[int] = None
        idem_settled_c = False
        try:
            while True:
                item = await aget_stream_item(out_q, loop)
                if item is None:
                    break
                if "error" in item:
                    err_bytes_c = json.dumps({"error": {"message": item["error"]}}).encode("utf-8")
                    if idem_scope_c is not None:
                        idempotency_registry.complete_success(idem_scope_c, status_code=500, response_bytes=err_bytes_c)
                        idem_settled_c = True
                    return Response(content=err_bytes_c, status_code=500, media_type="application/json")
                if item.get("done"):
                    finish_reason = item["finish_reason"]
                    prompt_n = item["prompt_tokens"]
                    cached_n = int(item.get("cached_tokens", 0))
                    comp_n = item["completion_tokens"]
                    gen_before_eos = item.get("generated_tokens_before_eos")
                    stopped_tid_c = item.get("stopped_token_id")
                    slo_span.finish(
                        prompt_tokens=prompt_n,
                        cached_tokens=cached_n,
                        completion_tokens=comp_n,
                        finish_reason=finish_reason,
                    )
                    continue
                slo_span.on_chunk()
                if item.get("reasoning"):
                    reason_parts.append(item["reasoning"])
                if item.get("content"):
                    content_parts.append(item["content"])
                if item.get("tool_calls"):
                    tool_calls.extend(item["tool_calls"])
        finally:
            if idem_scope_c is not None and not idem_settled_c and cancel_ev.is_set():
                idempotency_registry.abort_inflight(idem_scope_c)
            cancel_ev.set()
            slo_span.release()
            activity.exit()

        _maybe_record_turn_tokens(
            messages,
            tools,
            reasoning_effort,
            prompt_tokens,
            reason_parts,
            content_parts,
            tool_calls,
            finish_reason,
            gen_before_eos,
            stopped_tid_c,
        )

        if rl_res_id_c is not None:
            rate_limiter.reconcile_completion(rl_res_id_c, actual_output_tokens=comp_n)
        if tc_plan_c is not None:
            post_tc_c = tool_choice_governor.postprocess_assistant_output(
                tc_plan_c,
                text="".join(content_parts),
                tool_calls=tool_calls,
                strict=False,
            )
            tool_calls = list(post_tc_c.tool_calls)
            if not tool_calls and finish_reason == "tool_calls":
                finish_reason = "stop"

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": (
                sanitize_utf8_text_strict("".join(content_parts))
                if content_parts
                else (None if tool_calls else "")
            ),
        }
        if reason_parts:
            msg["reasoning_content"] = sanitize_utf8_text_strict("".join(reason_parts))
        if rf_plan_c is not None and rf_plan_c.mode != "text" and isinstance(msg.get("content"), str):
            rf_val_c = response_format_coordinator.validate_and_extract_output(rf_plan_c, msg["content"])
            if rf_val_c.stripped_markdown_fence and rf_val_c.clean_json_text is not None:
                msg["content"] = rf_val_c.clean_json_text
        if tool_calls:
            if tools:
                tool_calls, _ = tool_call_healer.validate_and_heal_batch(tool_calls, tools)
            msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]

        resp_payload_c = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {"cached_tokens": cached_n},
            },
        }
        if idem_scope_c is not None:
            raw_c = json.dumps(resp_payload_c, ensure_ascii=False).encode("utf-8")
            idempotency_registry.complete_success(idem_scope_c, status_code=200, response_bytes=raw_c)
            return Response(content=raw_c, status_code=200, media_type="application/json", headers=rl_headers_c)
        if rl_headers_c is not None:
            return JSONResponse(status_code=200, content=resp_payload_c, headers=rl_headers_c)
        return resp_payload_c

    @app.post("/v1/completions")
    async def legacy_completions(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        if not _scheduler_is_alive():
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "server_error", "message": "Scheduler thread is not running"}},
            )
        body_l, body_err_l = await _parse_json_body(request, anthropic=False)
        if body_err_l is not None or body_l is None:
            return body_err_l
        try:
            idem_key_l = idempotency_registry.extract_idempotency_key(request.headers)
            resolved_l = legacy_completions_bridge.resolve_request(
                body_l,
                max_vocab_id=(_tok_vocab_n - 1 if _tok_vocab_n > 0 else 201_087),
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

        if resolved_l.pretokenized_ids is not None:
            prompt_tokens_l = list(resolved_l.pretokenized_ids)
        else:
            prompt_tokens_l = await asyncio.to_thread(
                lambda: list(tokenizer.encode(resolved_l.rendered_prompt_text or "", add_special_tokens=False).ids)
            )
        if not prompt_tokens_l:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "prompt encoded to zero tokens"}},
            )
        if len(prompt_tokens_l) >= max_context:
            max_prompt_l = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": len(prompt_tokens_l),
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your prompt resulted in {len(prompt_tokens_l)} tokens "
                            f"(prompt is too long: {len(prompt_tokens_l)} tokens > {max_prompt_l} maximum)."
                        ),
                    }
                },
            )
        eff_max_tokens_l = min(resolved_l.max_tokens, max(1, max_context - len(prompt_tokens_l)))
        temp_l = default_temperature if resolved_l.temperature is None else resolved_l.temperature
        top_p_l = default_top_p if resolved_l.top_p is None else resolved_l.top_p

        loop_l = asyncio.get_running_loop()
        cancel_ev_l = threading.Event()
        tenant_id_l, qos_tier_l = classify_qos_tier(request.headers, body_l)
        idem_scope_l: Optional[str] = None
        if idem_key_l is not None:
            idem_acq_l = idempotency_registry.begin(
                tenant_id_l, idem_key_l, endpoint="/v1/completions", body=body_l, is_stream=resolved_l.stream
            )
            if idem_acq_l.action == "conflict_payload_mismatch":
                return JSONResponse(
                    status_code=422,
                    content={"error": {"type": "idempotency_error", "message": "Idempotency-Key reused with different request payload"}},
                )
            if idem_acq_l.action == "conflict_stream_in_flight":
                return JSONResponse(
                    status_code=409,
                    content={"error": {"type": "idempotency_error", "message": "Streaming request with this Idempotency-Key is already in flight"}},
                )
            if idem_acq_l.action == "replayed_cached" and idem_acq_l.cached_response_bytes is not None:
                return Response(
                    content=idem_acq_l.cached_response_bytes,
                    status_code=idem_acq_l.cached_status_code or 200,
                    headers=idem_acq_l.cached_headers,
                )
            if idem_acq_l.action == "follower_await":
                waited_l = await asyncio.to_thread(
                    idempotency_registry.wait_for_leader, idem_acq_l.scoped_key_hash
                )
                if waited_l is not None and waited_l.cached_response_bytes is not None:
                    return Response(
                        content=waited_l.cached_response_bytes,
                        status_code=waited_l.cached_status_code or 200,
                        headers=waited_l.cached_headers,
                    )
                return JSONResponse(
                    status_code=409,
                    content={"error": {"type": "idempotency_error", "message": "Concurrent leader execution aborted; retry request"}},
                )
            if idem_acq_l.action == "leader_execute":
                idem_scope_l = idem_acq_l.scoped_key_hash

        activity.enter()
        slo_span_l = _SLOSpan(
            tenant_id_l,
            slo_recorder,
            clock_fn,
            flight_recorder=flight_recorder,
            qos_shaper=qos_shaper,
            quota_ledger=quota_ledger,
            prompt_cache_savings=prompt_cache_savings,
            qos_tier=qos_tier_l,
        )
        raw_req_id_l, out_q_l = scheduler.submit(
            prompt_tokens_l,
            max_tokens=eff_max_tokens_l,
            temperature=temp_l,
            top_p=top_p_l,
            stop_strings=resolved_l.stop_sequences,
            loop=loop_l,
            cancelled=cancel_ev_l,
            tenant_id=tenant_id_l,
        )
        cmpl_id_l = f"cmpl-{raw_req_id_l}" if not str(raw_req_id_l).startswith("cmpl-") else str(raw_req_id_l)
        slo_span_l.bind_request(cmpl_id_l, len(prompt_tokens_l))
        created_l = int(time.time())
        empty_lp_l = (
            legacy_completions_bridge.format_legacy_logprobs([])
            if resolved_l.logprobs_top_k is not None
            else None
        )

        if resolved_l.stream:
            async def _legacy_sse_gen() -> AsyncIterator[bytes]:
                pending_get_l: Optional[asyncio.Task[Any]] = None
                seen_first_l = [False]
                try:
                    if resolved_l.echo_prefix_text:
                        yield legacy_completions_bridge.format_sse_chunk(
                            request_id=cmpl_id_l,
                            model=model_id,
                            created=created_l,
                            text_delta=sanitize_utf8_text_strict(resolved_l.echo_prefix_text),
                            logprobs_payload=empty_lp_l,
                        )
                    while True:
                        if pending_get_l is None:
                            pending_get_l = asyncio.ensure_future(aget_stream_item(out_q_l, loop_l))
                        done_set_l, _ = await asyncio.wait({pending_get_l}, timeout=sse_heartbeat_s)
                        if not done_set_l:
                            if not _scheduler_is_alive():
                                yield f"data: {json.dumps({'error': {'message': 'Scheduler thread stopped unexpectedly'}})}\n\n".encode("utf-8")
                                break
                            yield b": keepalive\n\n"
                            continue
                        item_l = pending_get_l.result()
                        pending_get_l = None
                        if item_l is None:
                            break
                        item_l = _maybe_coalesce_ready_backlog(item_l, out_q_l, seen_first_l)
                        if "error" in item_l:
                            yield f"data: {json.dumps({'error': {'message': item_l['error']}})}\n\n".encode("utf-8")
                            break
                        if item_l.get("done"):
                            fin_l = str(item_l.get("finish_reason") or "stop")
                            p_tok_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
                            c_tok_l = int(item_l.get("cached_tokens", 0))
                            g_tok_l = int(item_l.get("completion_tokens", 0))
                            slo_span_l.finish(
                                prompt_tokens=p_tok_l,
                                cached_tokens=c_tok_l,
                                completion_tokens=g_tok_l,
                                finish_reason=fin_l,
                            )
                            yield legacy_completions_bridge.format_sse_chunk(
                                request_id=cmpl_id_l,
                                model=model_id,
                                created=created_l,
                                text_delta="",
                                finish_reason=fin_l,
                                logprobs_payload=empty_lp_l,
                                usage={
                                    "prompt_tokens": p_tok_l,
                                    "completion_tokens": g_tok_l,
                                    "total_tokens": p_tok_l + g_tok_l,
                                    "prompt_tokens_details": {"cached_tokens": c_tok_l},
                                },
                            )
                            continue
                        slo_span_l.on_chunk()
                        piece_l = sanitize_utf8_text_strict(
                            (item_l.get("reasoning") or "") + (item_l.get("content") or "")
                        )
                        if piece_l:
                            yield legacy_completions_bridge.format_sse_chunk(
                                request_id=cmpl_id_l,
                                model=model_id,
                                created=created_l,
                                text_delta=piece_l,
                                logprobs_payload=empty_lp_l,
                            )
                    yield b"data: [DONE]\n\n"
                finally:
                    if idem_scope_l is not None:
                        idempotency_registry.abort_inflight(idem_scope_l)
                    if pending_get_l is not None and not pending_get_l.done():
                        pending_get_l.cancel()
                    cancel_ev_l.set()
                    slo_span_l.release()
                    activity.exit()

            return StreamingResponse(_legacy_sse_gen(), media_type="text/event-stream")

        text_parts_l: list[str] = []
        finish_reason_l = "stop"
        prompt_n_l = len(prompt_tokens_l)
        cached_n_l = 0
        comp_n_l = 0
        idem_settled_l = False
        try:
            while True:
                item_l = await aget_stream_item(out_q_l, loop_l)
                if item_l is None:
                    break
                if "error" in item_l:
                    err_bytes_l = json.dumps({"error": {"message": item_l["error"]}}).encode("utf-8")
                    if idem_scope_l is not None:
                        idempotency_registry.complete_success(idem_scope_l, status_code=500, response_bytes=err_bytes_l)
                        idem_settled_l = True
                    return Response(content=err_bytes_l, status_code=500, media_type="application/json")
                if item_l.get("done"):
                    finish_reason_l = str(item_l.get("finish_reason") or "stop")
                    prompt_n_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
                    cached_n_l = int(item_l.get("cached_tokens", 0))
                    comp_n_l = int(item_l.get("completion_tokens", 0))
                    slo_span_l.finish(
                        prompt_tokens=prompt_n_l,
                        cached_tokens=cached_n_l,
                        completion_tokens=comp_n_l,
                        finish_reason=finish_reason_l,
                    )
                    continue
                slo_span_l.on_chunk()
                if item_l.get("reasoning"):
                    text_parts_l.append(item_l["reasoning"])
                if item_l.get("content"):
                    text_parts_l.append(item_l["content"])
        finally:
            if idem_scope_l is not None and not idem_settled_l and cancel_ev_l.is_set():
                idempotency_registry.abort_inflight(idem_scope_l)
            cancel_ev_l.set()
            slo_span_l.release()
            activity.exit()

        resp_payload_l = legacy_completions_bridge.format_completion_response(
            request_id=cmpl_id_l,
            model=model_id,
            created=created_l,
            text=sanitize_utf8_text_strict("".join(text_parts_l)),
            finish_reason=finish_reason_l,
            prompt_tokens=prompt_n_l,
            completion_tokens=comp_n_l,
            cached_tokens=cached_n_l,
            echo_prefix_text=sanitize_utf8_text_strict(resolved_l.echo_prefix_text),
            logprobs_payload=empty_lp_l,
        )
        if idem_scope_l is not None:
            raw_l = json.dumps(resp_payload_l, ensure_ascii=False).encode("utf-8")
            idempotency_registry.complete_success(idem_scope_l, status_code=200, response_bytes=raw_l)
            return Response(content=raw_l, status_code=200, media_type="application/json")
        return resp_payload_l

    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    }
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        stream_r = bool(body.get("stream", False))
        rf_plan_r = None
        try:
            if body.get("text") is not None:
                rf_plan_r = response_format_coordinator.resolve_openai_responses(body.get("text"))
            resolved = responses_bridge.resolve_request(body)
        except KeyError as exc:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Previous response {exc.args[0]!r} not found"}},
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

        messages_r, prompt_tokens_r = await asyncio.to_thread(
            _render_and_encode_guarded, resolved.messages, resolved.tools, resolved.reasoning_effort
        )
        if len(prompt_tokens_r) >= max_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "message": f"prompt is too long: {len(prompt_tokens_r)} tokens > {max_prompt} maximum",
                    }
                },
            )

        temp_r = resolved.temperature if resolved.temperature is not None else default_temperature
        top_p_r = resolved.top_p if resolved.top_p is not None else default_top_p
        eff_model_r = str(body.get("model") or model_id)
        loop_r = asyncio.get_running_loop()
        cancel_ev_r = threading.Event()
        tenant_r, qos_r = classify_qos_tier(request.headers, body)
        activity.enter()
        slo_span_r = _SLOSpan(
            tenant_r,
            slo_recorder,
            clock_fn,
            flight_recorder=flight_recorder,
            qos_shaper=qos_shaper,
            quota_ledger=quota_ledger,
            prompt_cache_savings=prompt_cache_savings,
            qos_tier=qos_r,
        )
        req_id_r, out_q_r = scheduler.submit(
            prompt_tokens_r,
            max_tokens=resolved.max_tokens,
            temperature=temp_r,
            top_p=top_p_r,
            loop=loop_r,
            cancelled=cancel_ev_r,
            tenant_id=tenant_r,
        )
        slo_span_r.bind_request(req_id_r, len(prompt_tokens_r))

        if stream_r:
            assembler_r = ResponsesStreamAssemblerV3(
                model=eff_model_r,
                resolved=resolved,
                bridge=responses_bridge,
            )

            async def _responses_sse_gen() -> AsyncIterator[bytes]:
                pending_get_r: Optional[asyncio.Task[Any]] = None
                sr_reason: list[str] = []
                sr_content: list[str] = []
                sr_tools: list[dict[str, Any]] = []
                next_call_idx = 0
                try:
                    for frame in assembler_r.open_stream():
                        yield frame.encode_sse()
                    while True:
                        if pending_get_r is None:
                            pending_get_r = asyncio.ensure_future(aget_stream_item(out_q_r, loop_r))
                        done_set, _ = await asyncio.wait({pending_get_r}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                for frame in assembler_r.fail("server_error", "Scheduler thread stopped unexpectedly"):
                                    yield frame.encode_sse()
                                break
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get_r.result()
                        pending_get_r = None
                        if item is None:
                            break
                        if "error" in item:
                            for frame in assembler_r.fail("server_error", str(item["error"])):
                                yield frame.encode_sse()
                            break
                        if item.get("done"):
                            r_fin = item["finish_reason"]
                            r_pn = item["prompt_tokens"]
                            r_cn = int(item.get("cached_tokens", 0))
                            r_comp = item["completion_tokens"]
                            r_gen = item.get("generated_tokens_before_eos")
                            r_stop_tid = item.get("stopped_token_id")
                            slo_span_r.finish(
                                prompt_tokens=r_pn,
                                cached_tokens=r_cn,
                                completion_tokens=r_comp,
                                finish_reason=r_fin,
                            )
                            _maybe_record_turn_tokens(
                                messages_r,
                                resolved.tools,
                                resolved.reasoning_effort,
                                prompt_tokens_r,
                                sr_reason,
                                sr_content,
                                sr_tools,
                                r_fin,
                                r_gen,
                                r_stop_tid,
                            )
                            comm_ids: Optional[Tuple[int, ...]] = None
                            if r_gen is not None and _end_sampling_tid is not None and r_stop_tid == _end_sampling_tid:
                                comm_ids = tuple(int(t) for t in prompt_tokens_r) + tuple(int(t) for t in r_gen) + (int(_end_sampling_tid),)
                            for frame in assembler_r.finalize(
                                finish_reason=r_fin,
                                prompt_tokens=r_pn,
                                cached_tokens=r_cn,
                                completion_tokens=r_comp,
                                committed_token_ids=comm_ids,
                            ):
                                yield frame.encode_sse()
                            continue
                        slo_span_r.on_chunk()
                        if item.get("tool_calls"):
                            sr_tools.extend(item["tool_calls"])
                        if item.get("reasoning"):
                            sr_reason.append(item["reasoning"])
                            for frame in assembler_r.push_reasoning_delta(item["reasoning"]):
                                yield frame.encode_sse()
                        if item.get("content"):
                            sr_content.append(item["content"])
                            for frame in assembler_r.push_text_delta(item["content"]):
                                yield frame.encode_sse()
                        tc_deltas = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
                        if tc_deltas:
                            for tc in tc_deltas:
                                fn = tc.get("function") or {}
                                c_idx = int(tc.get("index", next_call_idx))
                                if c_idx >= next_call_idx:
                                    next_call_idx = c_idx + 1
                                for frame in assembler_r.push_function_call_delta(
                                    call_index=c_idx,
                                    call_id=tc.get("id"),
                                    name=fn.get("name"),
                                    arguments_delta=str(fn.get("arguments") or ""),
                                ):
                                    yield frame.encode_sse()
                finally:
                    if pending_get_r is not None and not pending_get_r.done():
                        pending_get_r.cancel()
                    cancel_ev_r.set()
                    slo_span_r.release()
                    activity.exit()

            return StreamingResponse(_responses_sse_gen(), media_type="text/event-stream")
        r_reason: list[str] = []
        r_content: list[str] = []
        r_tools: list[dict[str, Any]] = []
        r_finish = "stop"
        r_prompt_n = len(prompt_tokens_r)
        r_cached_n = 0
        r_comp_n = 0
        r_gen_before_eos: Any = None
        r_stopped_tid: Optional[int] = None
        try:
            while True:
                item = await aget_stream_item(out_q_r, loop_r)
                if item is None:
                    break
                if "error" in item:
                    return JSONResponse(status_code=500, content={"error": {"message": item["error"]}})
                if item.get("done"):
                    r_finish = item["finish_reason"]
                    r_prompt_n = item["prompt_tokens"]
                    r_cached_n = int(item.get("cached_tokens", 0))
                    r_comp_n = item["completion_tokens"]
                    r_gen_before_eos = item.get("generated_tokens_before_eos")
                    r_stopped_tid = item.get("stopped_token_id")
                    slo_span_r.finish(
                        prompt_tokens=r_prompt_n,
                        cached_tokens=r_cached_n,
                        completion_tokens=r_comp_n,
                        finish_reason=r_finish,
                    )
                    continue
                slo_span_r.on_chunk()
                if item.get("reasoning"):
                    r_reason.append(item["reasoning"])
                if item.get("content"):
                    r_content.append(item["content"])
                if item.get("tool_calls"):
                    r_tools.extend(item["tool_calls"])
        finally:
            cancel_ev_r.set()
            slo_span_r.release()
            activity.exit()

        _maybe_record_turn_tokens(
            messages_r,
            resolved.tools,
            resolved.reasoning_effort,
            prompt_tokens_r,
            r_reason,
            r_content,
            r_tools,
            r_finish,
            r_gen_before_eos,
            r_stopped_tid,
        )
        committed_ids: Optional[Tuple[int, ...]] = None
        if r_gen_before_eos is not None and _end_sampling_tid is not None and r_stopped_tid == _end_sampling_tid:
            committed_ids = tuple(int(t) for t in prompt_tokens_r) + tuple(int(t) for t in r_gen_before_eos) + (int(_end_sampling_tid),)

        content_out_r = "".join(r_content)
        if rf_plan_r is not None and rf_plan_r.mode != "text":
            rf_val_r = response_format_coordinator.validate_and_extract_output(rf_plan_r, content_out_r)
            if rf_val_r.stripped_markdown_fence and rf_val_r.clean_json_text is not None:
                content_out_r = rf_val_r.clean_json_text

        return responses_bridge.build_and_store_response(
            model=str(body.get("model") or model_id),
            resolved=resolved,
            content=content_out_r,
            reasoning_content="".join(r_reason),
            tool_calls=r_tools,
            finish_reason=r_finish,
            prompt_tokens=r_prompt_n,
            cached_tokens=r_cached_n,
            completion_tokens=r_comp_n,
            committed_token_ids=committed_ids,
        )

    @app.get("/v1/responses/{response_id}")
    async def get_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        rec = responses_bridge.get_stored(response_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {
            "id": rec.response_id,
            "object": "response",
            "created_at": int(rec.created_at),
            "model": rec.model,
            "status": "completed",
            "messages": list(rec.full_messages),
        }

    @app.delete("/v1/responses/{response_id}")
    async def delete_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if not responses_bridge.delete_stored(response_id):
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {"id": response_id, "object": "response.deleted", "deleted": True}

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err

        def _encode_count(
            msgs_c: list[dict[str, Any]],
            tools_c: Optional[list[dict[str, Any]]],
            effort_c: Optional[str],
        ) -> int:
            rendered_c = render_inkling2_prompt(msgs_c, tools=tools_c, reasoning_effort=effort_c)
            return len(tokenizer.encode(rendered_c, add_special_tokens=False).ids)

        try:
            res_c = await asyncio.to_thread(
                count_tokens_planner.count_tokens,
                body,
                encode_fn=_encode_count,
                max_context=max_context,
                advertised_context=eff_advertised_context,
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        return JSONResponse(
            status_code=200,
            content=res_c.to_anthropic_response(),
            headers=res_c.to_extended_headers(),
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "overloaded_error",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        try:
            anth_breakpoints = anthropic_cache_planner.extract_breakpoints(body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        messages, tools, reasoning_effort = _anthropic_to_openai_messages(body)
        raw_tools_a = tools
        tc_plan_a = None
        if body.get("tool_choice") is not None:
            try:
                tc_plan_a = tool_choice_governor.resolve_anthropic_messages(tools, body.get("tool_choice"))
            except (ToolChoiceConstraintError, ValueError) as exc:
                return JSONResponse(
                    status_code=400,
                    content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
                )
            tools = list(tc_plan_a.effective_tools) if tc_plan_a.effective_tools else None
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 4096)
        temperature = float(
            body["temperature"] if body.get("temperature") is not None else default_temperature
        )
        top_p = float(body["top_p"] if body.get("top_p") is not None else default_top_p)
        raw_stop = body.get("stop_sequences")
        stop_strings = tuple(str(s) for s in raw_stop) if isinstance(raw_stop, list) else ()

        pre_est_a = pretokenization_guard.estimate(messages, tools=tools)
        if _allow_early_pretoken_400 and pre_est_a.guaranteed_over_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"prompt is too long: >= {pre_est_a.strict_lower_bound_tokens} tokens > {max_prompt} maximum",
                    }
                },
            )

        messages, prompt_tokens = await asyncio.to_thread(
            _render_and_encode_guarded, messages, tools, reasoning_effort
        )
        if not pre_est_a.is_compaction:
            pretokenization_guard.observe_actual_encoding(pre_est_a, len(prompt_tokens))
        if len(prompt_tokens) >= max_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum",
                    }
                },
            )

        loop = asyncio.get_running_loop()
        cancel_ev = threading.Event()
        tenant_id, qos_tier = classify_qos_tier(request.headers, body)
        rl_res_id_a: Optional[str] = None
        rl_headers_a: Optional[dict[str, str]] = None
        if _enforce_rate_limits or (tenant_id in rate_limiter._overrides):
            rl_dec_a = rate_limiter.check_and_reserve(
                tenant_id,
                qos_tier=qos_tier,
                uncached_input_tokens=len(prompt_tokens),
                cached_input_tokens=0,
                reserved_output_tokens=min(max(1, max_tokens), 1024),
            )
            rl_headers_a = rate_limiter.format_anthropic_headers(rl_dec_a)
            if not rl_dec_a.allowed:
                return JSONResponse(
                    status_code=429,
                    headers=rl_headers_a,
                    content={
                        "type": "error",
                        "error": {
                            "type": "rate_limit_error",
                            "message": f"Rate limit exceeded on {rl_dec_a.limiting_dimension}; retry after {rl_headers_a.get('retry-after', '1')}s.",
                        },
                    },
                )
            rl_res_id_a = rl_dec_a.reservation_id
        activity.enter()
        slo_span_a = _SLOSpan(
            tenant_id,
            slo_recorder,
            clock_fn,
            flight_recorder=flight_recorder,
            qos_shaper=qos_shaper,
            quota_ledger=quota_ledger,
            prompt_cache_savings=prompt_cache_savings,
            qos_tier=qos_tier,
        )
        req_id, out_q = scheduler.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            cancelled=cancel_ev,
            tenant_id=tenant_id,
        )
        slo_span_a.bind_request(req_id, len(prompt_tokens))
        msg_id = f"msg_{req_id}"

        if stream:
            async def _anth_sse() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                seen_first_anth = [False]
                try:
                    yield _sse_event(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model_id,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": len(prompt_tokens), "output_tokens": 0},
                            },
                        },
                    )
                    blk_idx = -1
                    cur_type: Optional[str] = None
                    open_tool_indices: dict[int, int] = {}
                    s_reason_a: list[str] = []
                    s_content_a: list[str] = []
                    s_tcs_a: list[dict[str, Any]] = []
                    stop_reason = "end_turn"
                    matched_stop_a: Optional[str] = None
                    stop_holdback_a = StreamingStopSequenceHoldbackV3(stop_strings)
                    comp_n = 0

                    def _close_open() -> Optional[bytes]:
                        nonlocal cur_type
                        if cur_type is None:
                            return None
                        was_thinking = cur_type == "thinking"
                        cur_type = None
                        stop_ev = _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                        if was_thinking:
                            sig = thinking_signature_codec.sign_thinking(
                                "".join(s_reason_a), model_id=model_id, block_index=blk_idx
                            )
                            sig_ev = _sse_event(
                                "content_block_delta",
                                thinking_signature_codec.format_sse_signature_delta(blk_idx, sig),
                            )
                            return sig_ev + stop_ev
                        return stop_ev

                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                yield _sse_event(
                                    "error",
                                    {"type": "error", "error": {"type": "api_error", "message": "Scheduler thread stopped unexpectedly"}},
                                )
                                break
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None:
                            break
                        item = _maybe_coalesce_ready_backlog(item, out_q, seen_first_anth)
                        if "error" in item:
                            yield _sse_event("error", {"type": "error", "error": {"type": "api_error", "message": item["error"]}})
                            break
                        if item.get("done"):
                            fr = item["finish_reason"]
                            _maybe_record_turn_tokens(
                                messages,
                                tools,
                                reasoning_effort,
                                prompt_tokens,
                                s_reason_a,
                                s_content_a,
                                s_tcs_a,
                                fr,
                                item.get("generated_tokens_before_eos"),
                                item.get("stopped_token_id"),
                            )
                            stop_reason = "tool_use" if fr == "tool_calls" else ("max_tokens" if fr == "length" else "end_turn")
                            comp_n = int(item["completion_tokens"])
                            slo_span_a.finish(
                                prompt_tokens=item["prompt_tokens"],
                                cached_tokens=int(item.get("cached_tokens", 0)),
                                completion_tokens=comp_n,
                                finish_reason=fr,
                            )
                            continue
                        slo_span_a.on_chunk()
                        if item.get("reasoning"):
                            s_reason_a.append(item["reasoning"])
                            if cur_type != "thinking":
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "thinking"
                                yield _sse_event(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}},
                                )
                            yield _sse_event(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": item["reasoning"]}},
                            )
                        if item.get("content"):
                            hold_res = stop_holdback_a.push(item["content"])
                            if hold_res.safe_to_emit:
                                s_content_a.append(hold_res.safe_to_emit)
                                if cur_type != "text":
                                    c = _close_open()
                                    if c:
                                        yield c
                                    blk_idx += 1
                                    cur_type = "text"
                                    yield _sse_event(
                                        "content_block_start",
                                        {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}},
                                    )
                                yield _sse_event(
                                    "content_block_delta",
                                    {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": hold_res.safe_to_emit}},
                                )
                            if hold_res.stopped:
                                matched_stop_a = hold_res.matched_stop_sequence
                                stop_reason = "stop_sequence"
                                cancel_ev.set()
                                break
                        # Stream tool_use blocks incrementally token-by-token (fixes 15-25s silent pause on large tool calls!)
                        for tcd in item.get("tool_call_deltas") or []:
                            t_idx = int(tcd.get("index", 0))
                            fn_d = tcd.get("function") or {}
                            if t_idx not in open_tool_indices:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "tool_use"
                                open_tool_indices[t_idx] = blk_idx
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tcd.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn_d.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                            arg_piece = fn_d.get("arguments", "")
                            if arg_piece:
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": open_tool_indices[t_idx],
                                        "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                                    },
                                )
                        for tc in item.get("tool_calls") or []:
                            s_tcs_a.append(tc)
                            t_idx = int(tc.get("index", -1))
                            if t_idx in open_tool_indices:
                                open_tool_indices.pop(t_idx, None)
                                c = _close_open()
                                if c:
                                    yield c
                            else:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                fn = tc.get("function") or {}
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": blk_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments", "{}")},
                                    },
                                )
                                yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

                    tail_hold = stop_holdback_a.flush_final()
                    if tail_hold.safe_to_emit:
                        s_content_a.append(tail_hold.safe_to_emit)
                        if cur_type != "text":
                            c = _close_open()
                            if c:
                                yield c
                            blk_idx += 1
                            cur_type = "text"
                            yield _sse_event(
                                "content_block_start",
                                {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}},
                            )
                        yield _sse_event(
                            "content_block_delta",
                            {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": tail_hold.safe_to_emit}},
                        )
                    c = _close_open()
                    if c:
                        yield c
                    yield _sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": ("stop_sequence" if matched_stop_a is not None else stop_reason),
                                "stop_sequence": matched_stop_a,
                            },
                            "usage": {"output_tokens": comp_n},
                        },
                    )
                    yield _sse_event("message_stop", {"type": "message_stop"})
                finally:
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    cancel_ev.set()
                    slo_span_a.release()
                    activity.exit()

            return StreamingResponse(_anth_sse(), media_type="text/event-stream")

        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish_reason = "stop"
        prompt_n = len(prompt_tokens)
        cached_n_a = 0
        comp_n = 0
        gen_before_eos_a: Any = None
        stopped_tid_a: Optional[int] = None
        try:
            while True:
                item = await aget_stream_item(out_q, loop)
                if item is None:
                    break
                if "error" in item:
                    return JSONResponse(status_code=500, content={"error": {"type": "api_error", "message": item["error"]}})
                if item.get("done"):
                    finish_reason = item["finish_reason"]
                    prompt_n = item["prompt_tokens"]
                    cached_n_a = int(item.get("cached_tokens", 0))
                    comp_n = item["completion_tokens"]
                    gen_before_eos_a = item.get("generated_tokens_before_eos")
                    stopped_tid_a = item.get("stopped_token_id")
                    slo_span_a.finish(
                        prompt_tokens=prompt_n,
                        cached_tokens=cached_n_a,
                        completion_tokens=comp_n,
                        finish_reason=finish_reason,
                    )
                    continue
                slo_span_a.on_chunk()
                if item.get("reasoning"):
                    reason_parts.append(item["reasoning"])
                if item.get("content"):
                    content_parts.append(item["content"])
                if item.get("tool_calls"):
                    tool_calls.extend(item["tool_calls"])
        finally:
            cancel_ev.set()
            slo_span_a.release()
            activity.exit()

        _maybe_record_turn_tokens(
            messages,
            tools,
            reasoning_effort,
            prompt_tokens,
            reason_parts,
            content_parts,
            tool_calls,
            finish_reason,
            gen_before_eos_a,
            stopped_tid_a,
        )

        if rl_res_id_a is not None:
            rate_limiter.reconcile_completion(rl_res_id_a, actual_output_tokens=comp_n)
        if tc_plan_a is not None:
            post_tc_a = tool_choice_governor.postprocess_assistant_output(
                tc_plan_a,
                text="".join(content_parts),
                tool_calls=tool_calls,
                strict=False,
            )
            tool_calls = list(post_tc_a.tool_calls)
            if not tool_calls and finish_reason == "tool_calls":
                finish_reason = "stop"

        blocks: list[dict[str, Any]] = []
        if reason_parts:
            blocks.append(
                thinking_signature_codec.attach_signature_to_block(
                    {"type": "thinking", "thinking": sanitize_utf8_text_strict("".join(reason_parts))},
                    model_id=model_id,
                    block_index=len(blocks),
                )
            )
        if content_parts:
            blocks.append({"type": "text", "text": sanitize_utf8_text_strict("".join(content_parts))})
        if tool_calls and tools:
            tool_calls, _ = tool_call_healer.validate_and_heal_batch(tool_calls, tools)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if not raw_args:
                inp_obj: dict[str, Any] = {}
            else:
                try:
                    parsed_inp = json.loads(raw_args)
                    inp_obj = parsed_inp if isinstance(parsed_inp, dict) else {"value": parsed_inp}
                except Exception:
                    inp_obj = {"_raw_arguments": str(raw_args)}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": fn.get("name", ""),
                    "input": inp_obj,
                }
            )
        stop_reason = (
            "tool_use" if finish_reason == "tool_calls"
            else ("max_tokens" if finish_reason == "length" else "end_turn")
        )
        if anth_breakpoints:
            bp_iter = iter(anth_breakpoints)

            def _enc_bp_len(pref_msgs: Sequence[dict[str, Any]], inc_tools: bool) -> int:
                spec_cur = next(bp_iter)
                sub_tools = (raw_tools_a[:spec_cur.tool_prefix_count] if raw_tools_a and inc_tools else None)
                rendered_bp = render_inkling2_prompt(
                    list(pref_msgs), tools=sub_tools, reasoning_effort=reasoning_effort
                )
                return len(tokenizer.encode(rendered_bp, add_special_tokens=False).ids)

            bp_plan = await asyncio.to_thread(
                anthropic_cache_planner.resolve_token_offsets,
                anth_breakpoints,
                encode_prefix_len_fn=_enc_bp_len,
                total_prompt_tokens=prompt_n,
            )
            anth_usage = anthropic_cache_planner.attribute_usage(
                total_prompt_tokens=prompt_n,
                matched_cached_tokens=cached_n_a,
                token_plan=bp_plan,
            ).to_anthropic_usage_dict(comp_n)
        else:
            anth_usage = {"input_tokens": prompt_n, "output_tokens": comp_n}
        resp_payload_a = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": anth_usage,
        }
        if rl_headers_a is not None:
            return JSONResponse(status_code=200, content=resp_payload_a, headers=rl_headers_a)
        return resp_payload_a

    return app


def run_v3_gguf_server(
    *,
    model_source: str,
    tokenizer_source: Optional[str],
    dspark_source: Optional[str],
    host: str,
    port: int,
    model_id: str,
    max_context: int,
    advertised_context: Optional[int] = None,
    max_batch_size: int,
    global_kv_pages: int,
    kv_mode: str,
    api_key: Optional[str],
    log_level: str,
    draft_depth: int = 7,
    idle_offload_ttl_s: float = 1800.0,
    host_kv_gb: float = 128.0,
    kv_disk_cache_dir: Optional[str] = None,
    kv_disk_gb: float = 256.0,
    system_prefix_file: Optional[str] = None,
    quest_topk_pages: int = 0,
    export_checkpoint: Optional[str] = None,
) -> int:
    """Boot the direct-GGUF 4-chip TPU v5p-8 v3 engine directly from a local `.gguf` or HTTPS URL."""
    if kv_mode not in V3_DIRECT_GGUF_KV_MODES:
        raise ValueError(
            f"Unsupported --kv-mode={kv_mode!r} for direct-GGUF v3 serving; "
            f"supported modes are {V3_DIRECT_GGUF_KV_MODES}."
        )
    if draft_depth < 0 or draft_depth > 15:
        raise ValueError(f"--draft-depth must be in [0, 15], got {draft_depth}")

    if (
        model_source
        and not model_source.startswith(("http://", "https://", "gs://", "s3://"))
        and model_source.lower().endswith(".gguf")
        and Path(model_source).is_file()
        and os.environ.get("TORAD_TPU_PREBOOT_GGUF_AUDIT", "1") != "0"
    ):
        from models.inkling2_small.serving.gguf_checkpoint_integrity import (
            ModelArtifactIntegrityAuditorV3,
        )

        audit_rep = ModelArtifactIntegrityAuditorV3().audit_gguf_file(model_source)
        if not audit_rep.passed:
            raise ValueError(
                f"Pre-boot GGUF integrity audit failed for {model_source!r}: "
                + "; ".join(audit_rep.errors)
            )

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()

    import jax
    import jax.numpy as jnp

    compile_cache_raw = os.environ.get(
        "TORAD_TPU_COMPILE_CACHE_DIR", str(Path.home() / ".cache" / "torad-tpu-jax-cache")
    ).strip()
    compile_cache_path = None
    if compile_cache_raw and compile_cache_raw.lower() != "none":
        compile_cache_path = Path(compile_cache_raw).expanduser()
        compile_cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(compile_cache_path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    from tokenizers import Tokenizer
    import uvicorn

    from models.inkling2_small.loader.gguf_stream_loader import (
        TOKENIZER_JSON_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        save_sharded_checkpoint,
        upload_compile_cache_to_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine

    cache_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    compile_cache_tag = f"ctx{max_context}-{kv_mode}-d{draft_depth}"
    sharded_source = is_sharded_checkpoint_source(model_source)
    if sharded_source:
        weights, dspark_w, ckpt_tok_path, _ = load_sharded_checkpoint(
            model_source,
            load_dspark=(draft_depth > 0),
            tokenizer_dst=(None if tokenizer_source else (cache_dir / "tokenizer.json")),
            compile_cache_dir=compile_cache_path,
            cache_tag=compile_cache_tag,
        )
        if dspark_source and dspark_w is None and draft_depth > 0:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if tokenizer_source:
            tok_src = tokenizer_source
            if tok_src.startswith(("http://", "https://", "gs://")):
                tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
            else:
                tok_path = Path(tok_src)
                if not tok_path.is_file():
                    raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        elif ckpt_tok_path is not None:
            tok_path = ckpt_tok_path
        else:
            tok_path = download_file_parallel(TOKENIZER_JSON_URL, cache_dir / "tokenizer.json", max_workers=8)
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tok_src = tokenizer_source or TOKENIZER_JSON_URL
        if tok_src.startswith(("http://", "https://", "gs://")):
            tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
        else:
            tok_path = Path(tok_src)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))

        weights = stream_load_inkling2_v3(model_source)
        dspark_w = None
        if dspark_source:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if export_checkpoint:
            save_sharded_checkpoint(
                weights,
                export_checkpoint,
                dspark_weights=dspark_w,
                tokenizer_path=tok_path,
                source_main=model_source,
                source_dspark=dspark_source,
            )

    kv_dt = jnp.int4 if kv_mode in ("int4", "hybrid_int4") else jnp.int8
    if global_kv_pages <= 0 or global_kv_pages == 1280:
        global_kv_pages = recommend_global_kv_pages(
            jax.devices(),
            max_slots=max_batch_size,
            has_dspark=(dspark_w is not None),
            kv_dtype_bytes=(0.5 if kv_mode in ("int4", "hybrid_int4") else 1.0),
            fallback_pages=max(1280, int(global_kv_pages)),
            include_hybrid_near_ring=(kv_mode == "hybrid_int4"),
        )
    engine = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=max_context,
        max_slots=max_batch_size,
        global_kv_pages=global_kv_pages,
        global_kv_dtype=kv_dt,
        global_kv_mode=kv_mode,
        draft_depth=draft_depth,
        idle_offload_ttl_s=(idle_offload_ttl_s if idle_offload_ttl_s > 0 else None),
        host_kv_budget_bytes=max(0, int(float(host_kv_gb) * (1024**3))),
        kv_disk_cache_dir=kv_disk_cache_dir,
        kv_disk_budget_bytes=max(1, int(float(kv_disk_gb) * (1024**3))),
        stop_token_ids=tuple(sorted(resolve_stop_token_ids(tokenizer))),
        quest_top_k_pages=(quest_topk_pages if quest_topk_pages > 0 else None),
    )
    warmup = partial(
        engine.warmup_shapes,
        decode_batches=tuple(b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= max_batch_size),
        include_stochastic=True,
        include_top_p=True,
        include_greedy=True,
        include_shared_prefix=True,
    )
    try:
        warmup_params = inspect.signature(engine.warmup_shapes).parameters
    except (TypeError, ValueError):
        warmup_params = {}
    keyword_params = {
        name for name, param in warmup_params.items()
        if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    # Only stage an engine that can compile secondary shapes without dummy execution
    # on live buffers. For the legacy signature, call once with its original arguments.
    staged = (
        os.environ.get("TORAD_TPU_STAGED_WARMUP", "1").strip() != "0"
        and {"tier", "run_dummy_exec"} <= keyword_params
    )
    foreground = partial(warmup, tier="essential" if staged else "all") if "tier" in keyword_params else warmup
    if "run_dummy_exec" in keyword_params:
        foreground = partial(foreground, run_dummy_exec=True)
    secondary = partial(warmup, tier="secondary", run_dummy_exec=False) if staged else None

    checkpoint_prefixes = dict.fromkeys(
        prefix.rstrip("/") or prefix
        for prefix in (model_source if sharded_source and model_source.startswith("gs://") else None,
                       export_checkpoint)
        if prefix
    )

    def upload_compile_cache() -> int:
        uploaded = 0
        for prefix in checkpoint_prefixes:
            try:
                upload_compile_cache_to_checkpoint(
                    compile_cache_path, prefix, cache_tag=compile_cache_tag
                )
            except Exception as exc:
                logging.getLogger(__name__).warning("Could not upload the JAX compile cache: %s", exc)
            else:
                uploaded += 1
        return uploaded

    background_warmer = BackgroundShapeWarmer(
        secondary_fn=secondary,
        compile_cache_dir=compile_cache_path,
        on_cache_dirty_fn=upload_compile_cache if checkpoint_prefixes and compile_cache_path is not None else None,
    )
    background_warmer.warm_essential(foreground)
    if system_prefix_file:
        sys_txt = Path(system_prefix_file).read_text(encoding="utf-8")
        if sys_txt:
            sys_prompt_str = render_inkling2_prompt([{"role": "system", "content": sys_txt}])
            sys_toks = list(tokenizer.encode(sys_prompt_str, add_special_tokens=False).ids)
            if sys_toks:
                engine.pin_system_prompt_tokens(sys_toks, name="system")

    canary_cfg = NumericalCanaryConfig.from_env()
    numerical_canary = None
    probe_fn = getattr(engine, "run_numerical_canary_probe", None)
    if canary_cfg.enabled and callable(probe_fn):
        numerical_canary = NumericalCanaryV3(probe_fn, tokenizer=tokenizer, config=canary_cfg)
        set_canary_hook = getattr(engine, "set_numerical_canary_hook", None)
        if callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
        boot_res = numerical_canary.run_boot_probe()
        if not boot_res.ok:
            print(
                f"[torad-tpu-serve] Numerical canary boot failed ({boot_res.reason}): "
                f"{boot_res.detail}; serving unhealthy for replacement.",
                file=sys.stderr,
                flush=True,
            )
    elif not canary_cfg.enabled:
        numerical_canary = NumericalCanaryV3(tokenizer=tokenizer, config=canary_cfg)

    scheduler = LiveTPUv3Scheduler(
        engine,
        tokenizer,
        use_dspark=(dspark_w is not None and draft_depth > 0),
        max_batch_size=max_batch_size,
    )
    hang_watchdog = SchedulerHangWatchdogV3(scheduler)
    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id=model_id,
        max_context=max_context,
        advertised_context=advertised_context,
        api_key=api_key,
        background_warmer=background_warmer,
        hang_watchdog=hang_watchdog,
        numerical_canary=numerical_canary,
    )
    print(
        f"[torad-tpu-serve] Direct-GGUF v3 listening on http://{host}:{port} "
        f"(model_id={model_id}, kv_mode={kv_mode}, dspark={dspark_w is not None and draft_depth > 0}, "
        f"draft_depth={draft_depth}, default_temp={V3_DEFAULT_TEMPERATURE}, default_top_p={V3_DEFAULT_TOP_P})",
        flush=True,
    )
    background_warmer.start()
    try:
        hang_watchdog.start()
        if numerical_canary is not None:
            numerical_canary.start()
        uvicorn.run(app, host=host, port=port, log_level=log_level)
    finally:
        if numerical_canary is not None:
            numerical_canary.stop()
        hang_watchdog.stop()
    return 0


__all__ = [
    "IncrementalTokenizerDecoder",
    "LiveTPUv3Scheduler",
    "V3_DEFAULT_TEMPERATURE",
    "V3_DEFAULT_TOP_P",
    "V3_DIRECT_GGUF_KV_MODES",
    "build_v3_app",
    "run_v3_gguf_server",
]
