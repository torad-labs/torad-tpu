# cython: annotation_typing=False
"""Explicit per-app dependencies shared by the protocol adapters."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional
from torad_tpu.api.streaming.coalescing import AdaptiveSSECoalescerPolicyV3
from torad_tpu.api.loops import AgentToolLoopBreakerV3
from torad_tpu.api.anthropic.tokens import AnthropicCountTokensPlannerV3
from torad_tpu.api.anthropic.citations import AnthropicDocumentAndCitationsBridgeV3
from torad_tpu.api.anthropic.batches import AnthropicMessageBatchesAdapterV3
from torad_tpu.api.anthropic.breakpoints import AnthropicCacheBreakpointPlannerV3
from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer
from torad_tpu.fleet.shadow import CanaryShadowGateV3
from torad_tpu.cache.prefix.snapshots import AutoSystemPrefixDetectorV3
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
from torad_tpu.cache.transcript.continuity import TurnTranscriptTokenCache
from torad_tpu.api.activity import _ActivityTracker
from torad_tpu.api.preemption import _GCPPreemptionWatcher


@dataclass(slots=True)
class RuntimeCounters:
    hbm_seeded: bool = False
    seeded_hbm_gib: float = 0.0
    last_token_monotonic: float | None = None
    compaction_self_heals: int = 0
    sse_coalesces: int = 0
    kv_digest_epoch: int = 0
    rejected_short_messages: int = 0
    completed_message_count: int = 0
    completed_message_digest: int = 0


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class ApiSettings:
    model_id: str
    max_context: int
    advertised_context: int
    api_key: Optional[str]
    admin_api_key: Optional[str]
    handoff_key: bytes | None
    replica_id: str
    default_temperature: float
    default_top_p: float
    sse_heartbeat_s: float
    batch_poll_interval_s: float
    enforce_rate_limits: bool
    request_log_enabled: bool
    min_message_input_tokens: int = 0
    manifest_sha256: str | None = None
    tokenizer_sha256: str | None = None
    build_sha: str = ""
    instance_id: str = ""


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class RuntimeServices:
    scheduler: Scheduler
    clock_fn: Callable[[], float]
    preempt_watcher: _GCPPreemptionWatcher
    background_warmer: Optional[BackgroundShapeWarmer]
    hang_watchdog: SchedulerHangWatchdogV3
    numerical_canary: Optional[NumericalCanaryV3]
    canary_gate: Optional[CanaryShadowGateV3]
    boot_bench: Optional[dict[str, Any]]


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class PromptServices:
    tokenizer: Any
    vision_encoder: Optional[Any]
    vocab_size: int
    allow_early_rejection: bool
    end_sampling_id: int | None
    turn_token_cache: TurnTranscriptTokenCache
    auto_pin_detector: AutoSystemPrefixDetectorV3
    pretokenization_guard: PreTokenizationContextGuardV3
    compaction_advisor: ConversationCompactionAdvisorV3
    proactive_compactor: ProactiveCompactionCoordinatorV3
    block_deduplicator: IntraSessionBlockDeduplicatorV3
    message_canonicalizer: ProtocolMessageCanonicalizerV3


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class RequestPolicy:
    qos_shaper: TenantQoSShaperV3
    quota_ledger: TenantCostLedgerV3
    idempotency_registry: IdempotencySingleflightRegistryV3
    qos_admission_queue: StarvationFreeQoSAdmissionQueueV3
    rate_limiter: MultiDimensionalRateLimiterV3
    deadline_propagator: DeadlineBudgetPropagatorV3
    logit_bias_compiler: LogitBiasCompilerV3
    fork_coordinator: ParallelSampleForkCoordinatorV3
    tool_choice_governor: ToolChoiceAndParallelGovernorV3
    tool_loop_breaker: AgentToolLoopBreakerV3
    response_format_coordinator: ResponseFormatAndJSONCoordinatorV3
    tool_call_healer: DeterministicToolCallHealerV3
    sse_coalescer_policy: AdaptiveSSECoalescerPolicyV3
    supports_request_seed: bool
    submit_keywords: frozenset[str]
    submit_accepts_kwargs: bool


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class ProtocolServices:
    anthropic_doc_bridge: AnthropicDocumentAndCitationsBridgeV3
    anthropic_cache_planner: AnthropicCacheBreakpointPlannerV3
    count_tokens_planner: AnthropicCountTokensPlannerV3
    thinking_signature_codec: ThinkingBlockSignatureCodecV3
    legacy_completions_bridge: LegacyCompletionsAndFIMBridgeV3
    responses_bridge: StatefulResponsesBridgeV3


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class Telemetry:
    activity: _ActivityTracker
    slo_recorder: RollingSLORecorderV3
    dspark_window: RollingDeltaWindow
    client_counters: ClientRequestCounterRegistry
    flight_recorder: ServingFlightRecorderV3
    prompt_cache_savings: PromptCacheSavingsLedgerV3
    think_time_predictor: AgentThinkTimePredictorV3
    trace_recorder: GenAITracePropagatorAndRecorderV3
    alert_evaluator: StatefulFleetAlertEvaluatorV3
    kv_topology_inspector: KVCacheTopologyInspectorV3


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class FleetServices:
    kv_page_directory: FleetKVPageDirectoryV3
    kv_handoff: DisaggKVHandoffEndpointV3 | None
    spot_evacuator: SpotPreemptionEvacuatorV3


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class BatchServices:
    offline_batch_spooler: OfflineBatchIdleSpoolerV3
    anthropic_batches_adapter: AnthropicMessageBatchesAdapterV3
    batch_work_ready: asyncio.Event


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class ApiServices:
    counters: RuntimeCounters
    stream_item: Callable[..., Awaitable[dict[str, Any] | None]]
    config: ApiSettings
    runtime: RuntimeServices
    prompts: PromptServices
    policy: RequestPolicy
    protocols: ProtocolServices
    telemetry: Telemetry
    fleet: FleetServices
    batches: BatchServices
