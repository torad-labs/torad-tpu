# cython: annotation_typing=False
"""Compose runtime services, install middleware and register routes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import inspect
import logging
import os
import time
from typing import Any, Callable, Mapping, Optional
from fastapi import FastAPI
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.config.speculation import parse_batch_draft_depths
from torad_tpu.api.streaming.coalescing import AdaptiveSSECoalescerPolicyV3
from torad_tpu.api.loops import AgentToolLoopBreakerV3
from torad_tpu.api.anthropic.tokens import AnthropicCountTokensPlannerV3
from torad_tpu.api.anthropic.citations import AnthropicDocumentAndCitationsBridgeV3
from torad_tpu.api.anthropic.batches import AnthropicMessageBatchesAdapterV3
from torad_tpu.api.anthropic.breakpoints import AnthropicCacheBreakpointPlannerV3
from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer
from torad_tpu.fleet.shadow import CanaryShadowGateV3
from torad_tpu.models.inkling2_small.chat import END_SAMPLING
from torad_tpu.cache.prefix.snapshots import AutoSystemPrefixDetectorV3
from torad_tpu.config.context import resolve_advertised_context
from torad_tpu.cache.prefix.dedup import IntraSessionBlockDeduplicatorV3
from torad_tpu.api.compaction import ConversationCompactionAdvisorV3
from torad_tpu.fleet.handoff import DisaggKVHandoffEndpointV3
from torad_tpu.observability.flight import ServingFlightRecorderV3
from torad_tpu.engine.watchdog import SchedulerHangWatchdogV3
from torad_tpu.observability.topology import KVCacheTopologyInspectorV3
from torad_tpu.api.logit_bias import LogitBiasCompilerV3
from torad_tpu.fleet.directory import FleetKVPageDirectoryV3
from torad_tpu.scheduler.policy.quota import TenantCostLedgerV3
from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3
from torad_tpu.engine.canary import NumericalCanaryV3
from torad_tpu.scheduler.policy.offline import OfflineBatchIdleSpoolerV3
from torad_tpu.api.openai.fim import LegacyCompletionsAndFIMBridgeV3
from torad_tpu.api.openai.state import StatefulResponsesBridgeV3
from torad_tpu.engine.speculation.branches import ParallelSampleForkCoordinatorV3
from torad_tpu.cache.prefix.compaction import ProactiveCompactionCoordinatorV3
from torad_tpu.observability.prometheus import StatefulFleetAlertEvaluatorV3
from torad_tpu.observability.savings import PromptCacheSavingsLedgerV3
from torad_tpu.api.messages import ProtocolMessageCanonicalizerV3
from torad_tpu.scheduler.policy.queue import StarvationFreeQoSAdmissionQueueV3
from torad_tpu.api.estimation import PreTokenizationContextGuardV3
from torad_tpu.api.middleware.deadline import DeadlineBudgetPropagatorV3
from torad_tpu.api.middleware.idempotency import IdempotencySingleflightRegistryV3
from torad_tpu.api.response_format import ResponseFormatAndJSONCoordinatorV3
from torad_tpu.scheduler.interface import Scheduler
from torad_tpu.scheduler.stream import aget_stream_item
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.observability.slo import (
    ClientRequestCounterRegistry,
    RollingDeltaWindow,
    RollingSLORecorderV3,
)
from torad_tpu.fleet.evacuation import SpotPreemptionEvacuatorV3
from torad_tpu.api.anthropic.signatures import ThinkingBlockSignatureCodecV3
from torad_tpu.scheduler.policy.shaping import TenantQoSShaperV3
from torad_tpu.api.middleware.rate_limit import MultiDimensionalRateLimiterV3
from torad_tpu.api.tool_schema import DeterministicToolCallHealerV3
from torad_tpu.api.tool_choice import ToolChoiceAndParallelGovernorV3
from torad_tpu.observability.tracing import GenAITracePropagatorAndRecorderV3
from torad_tpu.config.cache import KV_MODES as V3_DIRECT_GGUF_KV_MODES
from torad_tpu.config.engine import (
    DEFAULT_TEMPERATURE as V3_DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P as V3_DEFAULT_TOP_P,
)
from torad_tpu.config.http import (
    DEFAULT_BATCH_POLL_INTERVAL_S,
    DEFAULT_SSE_HEARTBEAT_S,
    HttpSettings,
    resolve_http_settings,
)
from torad_tpu.config.server import LaunchEnvironment, ServerConfig
from torad_tpu.cache.transcript.continuity import DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS, TurnTranscriptTokenCache
from torad_tpu.api.middleware.http import (
    _InferenceMiddleware,
    _RetryAfterMiddleware,
    _check_api_key,
    _supports_keyword,
)
from torad_tpu.api.activity import _ActivityTracker
from torad_tpu.api.preemption import (
    _GCPPreemptionWatcher,
    _probe_gcp_preempted_metadata,
)
from torad_tpu.api.services import (
    ApiServices,
    ApiSettings,
    BatchServices,
    FleetServices,
    PromptServices,
    ProtocolServices,
    RequestPolicy,
    RuntimeCounters,
    RuntimeServices,
    Telemetry,
)
from torad_tpu.api.diagnostics import _read_or_seed_chip0_hbm_gib, register_diagnostics
from torad_tpu.api.admin import register_admin, register_model_discovery
from torad_tpu.api.batches import _execute_offline_batches, register_batches
from torad_tpu.api.handoff import register_handoff
from torad_tpu.api.prompts import _active_vision_encoder, _render_and_encode_guarded
from torad_tpu.api.admission import _scheduler_is_alive
from torad_tpu.api.openai.chat import register_chat
from torad_tpu.api.openai.completions import register_completions
from torad_tpu.api.openai.responses import register_responses
from torad_tpu.api.anthropic.messages import register_messages


class _ReleasesGILOnEncode:
    """A `tokenizers.Tokenizer` whose single-text `encode` runs as a batch of one.

    `Tokenizer.encode` holds the GIL for the whole encode (about 0.3 s at 250K
    tokens), which freezes the scheduler thread and every stream on the replica;
    `encode_batch` releases it. Every other attribute is the wrapped tokenizer's.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, sequence: Any, pair: Any = None, *args: Any, **kwargs: Any) -> Any:
        if pair is not None or args:
            return self._tokenizer.encode(sequence, pair, *args, **kwargs)
        return self._tokenizer.encode_batch([sequence], **kwargs)[0]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)



def build_v3_app(
    scheduler: Scheduler,
    tokenizer: Any,
    *,
    model_id: str,
    max_context: int,
    advertised_context: Optional[int] = None,
    api_key: Optional[str] = None,
    admin_api_key: Optional[str] = None,
    batch_poll_interval_s: float = DEFAULT_BATCH_POLL_INTERVAL_S,
    boot_bench: Optional[dict[str, Any]] = None,
    manifest_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
    http_settings: HttpSettings | None = None,
    default_temperature: float = V3_DEFAULT_TEMPERATURE,
    default_top_p: float = V3_DEFAULT_TOP_P,
    enable_preemption_watcher: bool = True,
    preemption_probe_fn: Optional[Callable[[], Optional[bool]]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    owns_runtime: bool = True,
    offline_batch_spooler: OfflineBatchIdleSpoolerV3 | None = None,
    background_warmer: Optional[BackgroundShapeWarmer] = None,
    hang_watchdog: Optional[SchedulerHangWatchdogV3] = None,
    numerical_canary: Optional[NumericalCanaryV3] = None,
    canary_gate: Optional[CanaryShadowGateV3] = None,
    vision_encoder: Optional[Any] = None,
    sse_heartbeat_s: Optional[float] = None,
) -> FastAPI:
    from uuid import uuid4
    from torad_tpu import get_build_sha

    http = http_settings or resolve_http_settings(
        os.environ, model_id=model_id, api_key=api_key, admin_api_key=admin_api_key,
        batch_poll_interval_s=batch_poll_interval_s, sse_heartbeat_s=sse_heartbeat_s,
    )
    if callable(getattr(tokenizer, "encode_batch", None)):
        tokenizer = _ReleasesGILOnEncode(tokenizer)
    if hang_watchdog is None:
        hang_watchdog = SchedulerHangWatchdogV3(scheduler, clock_fn=clock_fn)
    else:
        hang_watchdog.bind_scheduler(scheduler)
    attach_watchdog = getattr(scheduler, "attach_watchdog", None)
    if callable(attach_watchdog):
        attach_watchdog(hang_watchdog)
    else:
        try:
            setattr(scheduler, "hang_watchdog", hang_watchdog)
        except (AttributeError, TypeError):
            pass

    if offline_batch_spooler is None:
        offline_batch_spooler = OfflineBatchIdleSpoolerV3(
            spool_dir=http.batch_spool_dir,
            clock=clock_fn,
        )

    batch_work_ready = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        batch_executor: Optional[asyncio.Task[Any]] = None
        try:
            hang_watchdog.start()
            if numerical_canary is not None and not http.min_message_input_tokens:
                numerical_canary.start()
            if not bool(hang_watchdog.status()["stalled"]):
                _read_or_seed_chip0_hbm_gib(services, stalled=False)
            if not http.min_message_input_tokens and callable(getattr(scheduler, "submit", None)):
                batch_work_ready.set()  # Also process persisted jobs on startup.
                batch_executor = asyncio.create_task(
                    _execute_offline_batches(services), name="offline-batch-executor"
                )
            _app.state.batch_executor = batch_executor
            yield
        finally:
            if batch_executor is not None:
                batch_executor.cancel()
                await asyncio.gather(batch_executor, return_exceptions=True)
            # Standalone apps own supplied workers. The launcher instead owns them
            # around uvicorn, including failures before the ASGI lifespan starts.
            workers = (
                (background_warmer, "stop"),
                (scheduler, "stop"),
                (getattr(scheduler, "engine", None), "close"),
            ) if owns_runtime else ()
            for component, method in (
                (preempt_watcher, "stop"),
                (numerical_canary, "stop"),
                (hang_watchdog, "stop"),
                *workers,
                (offline_batch_spooler, "close"),
            ):
                stop = getattr(component, method, None)
                if callable(stop):
                    try:
                        if component is scheduler and _supports_keyword(stop, "timeout"):
                            await asyncio.to_thread(stop, timeout=30.0)
                        else:
                            await asyncio.to_thread(stop)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Could not stop %s", type(component).__name__
                        )

    app = FastAPI(title="torad-tpu-serve v3 (Direct-GGUF 4-Chip TPU v5p-8)", lifespan=lifespan)
    trace_recorder = GenAITracePropagatorAndRecorderV3()
    app.state.trace_recorder = trace_recorder
    app.state.max_body_bytes = http.max_body_bytes
    app.add_middleware(_RetryAfterMiddleware)
    app.add_middleware(_InferenceMiddleware, recorder=trace_recorder, model=model_id)
    deadline_propagator = DeadlineBudgetPropagatorV3(clock=clock_fn)
    app.state.deadline_propagator = deadline_propagator
    anthropic_doc_bridge = AnthropicDocumentAndCitationsBridgeV3()
    app.state.anthropic_doc_bridge = anthropic_doc_bridge
    app.state.hang_watchdog = hang_watchdog
    eff_advertised_context = resolve_advertised_context(max_context, advertised_context)
    compaction_advisor = ConversationCompactionAdvisorV3(
        advertised_context=eff_advertised_context, hard_max_context=max_context,
    )
    app.state.compaction_advisor = compaction_advisor
    activity = _ActivityTracker(clock=clock_fn)
    preempt_watcher = _GCPPreemptionWatcher(
        enabled=enable_preemption_watcher,
        probe_fn=(preemption_probe_fn if preemption_probe_fn is not None else _probe_gcp_preempted_metadata),
    )
    app.state.activity_tracker = activity
    app.state.preemption_watcher = preempt_watcher
    slo_recorder = RollingSLORecorderV3(clock=clock_fn)
    app.state.slo_recorder = slo_recorder
    dspark_window = RollingDeltaWindow(window=64)
    app.state.dspark_window = dspark_window
    client_counters = ClientRequestCounterRegistry(max_clients=256)
    app.state.client_counters = client_counters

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
                scheduler_busy = scheduler.status().busy
                inflight, idle_s = activity.snapshot(scheduler_busy=scheduler_busy)
                return not scheduler_busy and inflight == 0 and idle_s >= numerical_canary.min_idle_s

            numerical_canary.set_idle_fn(canary_is_idle)
        set_canary_hook = getattr(_eng_init, "set_numerical_canary_hook", None)
        if owns_runtime and numerical_canary.enabled and callable(set_canary_hook):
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
        _mat_fn = getattr(_eng_init, "materialize_handoff_pages", None)
        kv_handoff = DisaggKVHandoffEndpointV3(
            replica_id=http.replica_id,
            tiered_kv=_eng_init.tiered_kv,
            prefix_cache=_eng_init.prefix_cache,
            hmac_secret=http.handoff_key,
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
    block_deduplicator = IntraSessionBlockDeduplicatorV3(
        enabled=http.dedup_blocks
    )
    app.state.block_deduplicator = block_deduplicator
    app.state.canary_gate = canary_gate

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

    kv_page_directory = FleetKVPageDirectoryV3(clock=clock_fn)
    app.state.kv_page_directory = kv_page_directory
    anthropic_cache_planner = AnthropicCacheBreakpointPlannerV3()
    app.state.anthropic_cache_planner = anthropic_cache_planner
    count_tokens_planner = AnthropicCountTokensPlannerV3(clock=clock_fn)
    app.state.count_tokens_planner = count_tokens_planner
    spot_evacuator = SpotPreemptionEvacuatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
    app.state.spot_evacuator = spot_evacuator
    idempotency_registry = IdempotencySingleflightRegistryV3(clock=clock_fn)
    app.state.idempotency_registry = idempotency_registry
    thinking_signature_codec = ThinkingBlockSignatureCodecV3(secret_key=http.signing_secret)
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
    logit_bias_compiler = LogitBiasCompilerV3(vocab_size=max(_tok_vocab_n, 201_088))
    app.state.logit_bias_compiler = logit_bias_compiler
    _allow_early_pretoken_400 = _tok_vocab_n >= 200_000

    turn_token_cache = TurnTranscriptTokenCache(
        max_total_tokens=(DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS if http.turn_token_cache_max_tokens is None
                          else http.turn_token_cache_max_tokens),
        clock=clock_fn,
    )
    app.state.turn_token_cache = turn_token_cache
    auto_pin_detector = AutoSystemPrefixDetectorV3(
        tokenizer,
        min_prefix_tokens=http.autopin_min_tokens,
        min_occurrences=http.autopin_min_occurrences,
        max_auto_pins=http.autopin_max_pins,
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


    sse_heartbeat_s = http.sse_heartbeat_s
    app.state.sse_heartbeat_s = sse_heartbeat_s

    submit_fn = getattr(scheduler, "submit", None)
    submit_parameters: Mapping[str, inspect.Parameter]
    try:
        submit_parameters = inspect.signature(submit_fn).parameters if callable(submit_fn) else {}
    except (ValueError, TypeError):
        submit_parameters = {}
    submit_keywords = {
        name
        for name, parameter in submit_parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    submit_accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in submit_parameters.values()
    )

    services = ApiServices(
        counters=RuntimeCounters(),
        stream_item=aget_stream_item,
        config=ApiSettings(
            model_id=model_id,
            max_context=max_context,
            advertised_context=eff_advertised_context,
            api_key=http.api_key,
            admin_api_key=http.admin_api_key,
            handoff_key=http.handoff_key,
            replica_id=http.replica_id,
            default_temperature=default_temperature,
            default_top_p=default_top_p,
            sse_heartbeat_s=sse_heartbeat_s,
            batch_poll_interval_s=http.batch_poll_interval_s,
            enforce_rate_limits=http.enforce_rate_limits,
            request_log_enabled=http.request_log_enabled,
            min_message_input_tokens=http.min_message_input_tokens,
            manifest_sha256=manifest_sha256,
            tokenizer_sha256=tokenizer_sha256,
            build_sha=get_build_sha(allow_checkout=not http.min_message_input_tokens),
            instance_id=uuid4().hex,
        ),
        runtime=RuntimeServices(
            scheduler=scheduler,
            clock_fn=clock_fn,
            preempt_watcher=preempt_watcher,
            background_warmer=background_warmer,
            hang_watchdog=hang_watchdog,
            numerical_canary=numerical_canary,
            canary_gate=canary_gate,
            boot_bench=boot_bench,
        ),
        prompts=PromptServices(
            tokenizer=tokenizer,
            vision_encoder=vision_encoder,
            vocab_size=_tok_vocab_n,
            allow_early_rejection=_allow_early_pretoken_400,
            end_sampling_id=_end_sampling_tid,
            turn_token_cache=turn_token_cache,
            auto_pin_detector=auto_pin_detector,
            pretokenization_guard=pretokenization_guard,
            compaction_advisor=compaction_advisor,
            proactive_compactor=proactive_compactor,
            block_deduplicator=block_deduplicator,
            message_canonicalizer=message_canonicalizer,
        ),
        policy=RequestPolicy(
            qos_shaper=qos_shaper,
            quota_ledger=quota_ledger,
            idempotency_registry=idempotency_registry,
            qos_admission_queue=qos_admission_queue,
            rate_limiter=rate_limiter,
            deadline_propagator=deadline_propagator,
            logit_bias_compiler=logit_bias_compiler,
            fork_coordinator=fork_coordinator,
            tool_choice_governor=tool_choice_governor,
            tool_loop_breaker=tool_loop_breaker,
            response_format_coordinator=response_format_coordinator,
            tool_call_healer=tool_call_healer,
            sse_coalescer_policy=sse_coalescer_policy,
            supports_request_seed=getattr(scheduler, "supports_request_seed", False),
            submit_keywords=frozenset(submit_keywords),
            submit_accepts_kwargs=submit_accepts_kwargs,
        ),
        protocols=ProtocolServices(
            anthropic_doc_bridge=anthropic_doc_bridge,
            anthropic_cache_planner=anthropic_cache_planner,
            count_tokens_planner=count_tokens_planner,
            thinking_signature_codec=thinking_signature_codec,
            legacy_completions_bridge=legacy_completions_bridge,
            responses_bridge=responses_bridge,
        ),
        telemetry=Telemetry(
            activity=activity,
            slo_recorder=slo_recorder,
            dspark_window=dspark_window,
            client_counters=client_counters,
            flight_recorder=flight_recorder,
            prompt_cache_savings=prompt_cache_savings,
            think_time_predictor=think_time_predictor,
            trace_recorder=trace_recorder,
            alert_evaluator=alert_evaluator,
            kv_topology_inspector=kv_topology_inspector,
        ),
        fleet=FleetServices(
            kv_page_directory=kv_page_directory,
            kv_handoff=kv_handoff,
            spot_evacuator=spot_evacuator,
        ),
        batches=BatchServices(
            offline_batch_spooler=offline_batch_spooler,
            anthropic_batches_adapter=anthropic_batches_adapter,
            batch_work_ready=batch_work_ready,
        ),
    )
    app.state.vision_encoder = _active_vision_encoder(services)

    register_diagnostics(app, services)
    register_model_discovery(app, services)
    register_messages(app, services)
    if http.min_message_input_tokens:
        # Only Messages goes through both the input floor and the completed-ID ledger.
        return app

    register_admin(app, services)
    register_batches(app, services)
    register_handoff(app, services)
    register_chat(app, services)
    register_completions(app, services)
    register_responses(app, services)

    from torad_tpu.api.qgre import mount_qgre_backend_contract_v1

    app.state.qgre_contract_registry = mount_qgre_backend_contract_v1(
        app,
        scheduler=scheduler,
        tokenizer=tokenizer,
        model_id=model_id,
        max_context=max_context,
        api_key=http.api_key,
        check_api_key=_check_api_key,
        render_chat_fn=partial(_render_and_encode_guarded, services),
        aget_stream_item=aget_stream_item,
        scheduler_is_alive=partial(_scheduler_is_alive, services),
        is_preempting=lambda: bool(preempt_watcher.draining),
        is_canary_healthy=lambda: numerical_canary is None or bool(numerical_canary.healthy),
        supports_request_seed=services.policy.supports_request_seed,
        submit_keywords=services.policy.submit_keywords,
        submit_accepts_kwargs=submit_accepts_kwargs,
        heartbeat_s=sse_heartbeat_s,
        default_temperature=default_temperature,
        default_top_p=default_top_p,
    )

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
    draft_depth: int = ServerConfig.draft_depth,
    idle_offload_ttl_s: float = ServerConfig.idle_offload_ttl_s,
    host_kv_gb: float = ServerConfig.host_kv_gb,
    kv_disk_cache_dir: Optional[str] = None,
    kv_disk_gb: float = ServerConfig.kv_disk_gb,
    system_prefix_file: Optional[str] = None,
    quest_topk_pages: int = 0,
    export_checkpoint: Optional[str] = None,
    mmproj_source: Optional[str] = None,
    disable_mmproj: bool = ServerConfig.disable_mmproj,
    batch_draft_depths: Optional[Any] = None,
    compact_snapshots: Optional[bool] = None,
    hicache_write_through: Optional[bool] = None,
    quest_min_context_tokens: Optional[int] = None,
) -> int:
    """Compatibility entrypoint for callers using the original keyword API."""
    from torad_tpu.startup import run_server

    defaults = LaunchEnvironment(os.environ)
    if batch_draft_depths is None:
        batch_draft_depths = defaults.batch_draft_depths
    return run_server(ServerConfig(
        model=model_source, tokenizer=tokenizer_source, dspark=dspark_source,
        host=host, port=port, model_id=model_id, api_key=api_key, log_level=log_level,
        max_context=max_context, max_batch_size=max_batch_size,
        advertised_context=advertised_context or 0,
        global_kv_pages=global_kv_pages,
        kv_mode=kv_mode,
        draft_depth=draft_depth,
        batch_draft_depths=(
            parse_batch_draft_depths(batch_draft_depths)
            if isinstance(batch_draft_depths, str)
            else batch_draft_depths
        ),
        idle_offload_ttl_s=idle_offload_ttl_s, host_kv_gb=host_kv_gb,
        kv_disk_cache_dir=kv_disk_cache_dir, kv_disk_gb=kv_disk_gb,
        system_prefix_file=system_prefix_file, export_checkpoint=export_checkpoint,
        mmproj=defaults.mmproj if mmproj_source is None else mmproj_source,
        disable_mmproj=disable_mmproj or defaults.disable_mmproj,
        quest_topk_pages=quest_topk_pages,
        quest_min_context_tokens=(defaults.quest_min_context_tokens
                                  if quest_min_context_tokens is None else quest_min_context_tokens),
        compact_snapshots=defaults.compact_snapshots if compact_snapshots is None else compact_snapshots,
        hicache_write_through=(defaults.hicache_write_through
                               if hicache_write_through is None else hicache_write_through),
        compile_cache_dir=defaults.compile_cache_dir,
    ))


__all__ = [
    "DEFAULT_SSE_HEARTBEAT_S",
    "DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS",
    "V3_DEFAULT_TEMPERATURE",
    "V3_DEFAULT_TOP_P",
    "V3_DIRECT_GGUF_KV_MODES",
    "TurnTranscriptTokenCache",
    "build_v3_app",
    "run_v3_gguf_server",
]
