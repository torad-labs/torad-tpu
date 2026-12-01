"""Serving runtime for Inkling 2 Small on 4-chip Cloud TPU v5p-8.

Uses lazy module-level `__getattr__` (PEP 562) so importing `prefill_ici`
to configure `LIBTPU_INIT_ARGS` never eagerly imports `jax` / `libtpu` first.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "models.inkling2_small.serving.chat_format": (
        "INKLING2_EFFORT_MAP",
        "Inkling2StreamParser",
        "ParsedDelta",
        "render_inkling2_prompt",
    ),
    "models.inkling2_small.serving.engine": (
        "LIVE_NAN_TOKEN_SENTINEL",
        "LiveSession",
        "LiveTPUv3Engine",
        "SWA_RING_SIZE",
    ),
    "models.inkling2_small.serving.http_app": (
        "IncrementalTokenizerDecoder",
        "LiveTPUv3Scheduler",
        "build_v3_app",
        "run_v3_gguf_server",
    ),
    "models.inkling2_small.serving.cli": (
        "ServerConfig",
        "build_arg_parser",
        "parse_server_args",
    ),
    "models.inkling2_small.serving.prefill_ici": (
        "V5P_PRODUCTION_LIBTPU_FLAGS",
        "ensure_v5p_libtpu_flags",
    ),
    "models.inkling2_small.serving.turn_continuity": (
        "AsyncTurnParker",
        "TurnTranscriptTokenCache",
    ),
    "models.inkling2_small.serving.batched_prefill_driver": (
        "MultiSessionPaddedPrefillBatch",
        "build_multi_session_padded_prefill_batch",
    ),
    "models.inkling2_small.serving.prompt_lookup_drafter": (
        "HybridDraftArbiterV3",
        "PLDProposal",
        "PromptLookupIndexV3",
        "TreeVerifyTopologyV3",
        "blend_pld_and_dspark_batch",
        "leviathan_point_mass_verify_numpy",
    ),
    "models.inkling2_small.serving.compact_snapshot_and_autopin": (
        "AutoPinCandidate",
        "AutoSystemPrefixDetectorV3",
        "CompactBoundarySnapshotV3",
        "compress_boundary_snapshot",
        "decompress_boundary_snapshot",
    ),
    "models.inkling2_small.serving.live_preemption": (
        "LivePreemptionCoordinatorV3",
        "PausedDecodeSession",
    ),
    "models.inkling2_small.serving.kv_ab_evaluator": (
        "KVABReportV3",
        "KVModeEvalCell",
        "PasskeyPromptCase",
        "PromotionDecisionV3",
        "build_multi_zone_passkey_prompts",
        "compare_v5p_hbm_kv_modes",
        "evaluate_kv_promotion_gate",
        "format_kv_ab_report_markdown",
        "run_kv_mode_ab_matrix",
    ),
    "models.inkling2_small.serving.nvme_kv_tier": (
        "NVMeKVTierV3",
        "WarmRestartCacheManifestV3",
        "load_warm_restart_manifest",
        "restore_into_tiered_and_prefix_cache",
        "save_warm_restart_manifest",
    ),
    "models.inkling2_small.serving.prefix_fleet_router": (
        "AsyncFleetHealthPollerV3",
        "BoundedLoadConsistentHashRingV3",
        "NoHealthyReplicaError",
        "ReplicaHealthSnapshot",
        "RouteDecision",
        "extract_routing_prefix_key",
    ),
    "models.inkling2_small.serving.radix_subpage_cache": (
        "RadixSubPageMatch",
        "RadixSubPageNode",
        "RadixSubPagePrefixTreeV3",
    ),
    "models.inkling2_small.serving.repo_span_drafter": (
        "SharedRepoSpanCorpusV3",
        "SpanChunkEntry",
        "TenantRepoIndexV3",
    ),
    "models.inkling2_small.serving.slo_telemetry": (
        "DynamicInterleavePacerV3",
        "MultiAgentTraceLoadgenV3",
        "RollingSLORecorderV3",
    ),
    "models.inkling2_small.serving.tree_spec_bridge": (
        "PLDPackedMetaCodecV3",
        "verify_tree_leviathan_jax",
    ),
    "models.inkling2_small.serving.adaptive_kv_controller": (
        "DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS",
        "INKLING2_GLOBAL_LAYER_IDS",
        "LayerAdaptiveQuestControllerV3",
        "LayerQuestSchedule",
        "allocate_integer_layer_budgets",
        "calibrate_layer_retrieval_weights",
    ),
    "models.inkling2_small.serving.disagg_kv_handoff": (
        "DisaggKVHandoffEndpointV3",
        "MAGIC_BUNDLE",
        "SessionHandoffDescriptor",
        "decode_kv_page_wire",
        "encode_kv_page_wire",
    ),
    "models.inkling2_small.serving.proactive_compaction_cache": (
        "CompactedPrefixCheckpoint",
        "CompactionAccelerationResult",
        "PrewarmJob",
        "ProactiveCompactionCoordinatorV3",
        "build_background_summary_prompt",
        "compute_messages_digest",
    ),
    "models.inkling2_small.serving.prometheus_fleet_exporter": (
        "AlertFiringV3",
        "AlertRuleSpecV3",
        "StatefulFleetAlertEvaluatorV3",
        "merge_prometheus_text_blocks",
        "render_engine_component_gauges",
    ),
    "models.inkling2_small.serving.structured_tool_grammar": (
        "CompiledToolSchemaV3",
        "IncrementalJSONToolFSMV3",
        "ToolJumpForwardDrafterV3",
        "blend_grammar_pld_dspark_batch",
        "compile_tool_schemas",
    ),
    "models.inkling2_small.serving.flight_recorder": (
        "AnomalyFinding",
        "FlightEvent",
        "ServingFlightRecorderV3",
        "sanitize_Correlation_id",
        "verify_and_load_incident_bundle",
    ),
    "models.inkling2_small.serving.spec_depth_autotuner": (
        "OnlineSpecDepthAutotunerV3",
        "SpecAction",
        "TPUv5pSpecCostModelV3",
        "build_active_depth_mask_np",
        "classify_spec_regime",
    ),
    "models.inkling2_small.serving.speculative_tool_prefetch": (
        "SpeculativeTurnPrefetchCoordinatorV3",
        "ToolResultTokenMemoV3",
        "TurnContinuationSeed",
    ),
    "models.inkling2_small.serving.tenant_qos_shaper": (
        "AdmissionGateVerdict",
        "QueueFullError",
        "QueuedQoSTicket",
        "TenantQoSShaperV3",
        "classify_qos_tier",
    ),
    "models.inkling2_small.serving.canary_shadow_gate": (
        "CanaryGateVerdict",
        "CanaryProbeSpec",
        "CanaryShadowGateV3",
        "ROLLOUT_STAGES",
        "ShadowComparisonSample",
        "build_synthetic_canary_probes",
    ),
    "models.inkling2_small.serving.numerical_canary": (
        "NumericalCanaryCheckResult",
        "NumericalCanaryConfig",
        "NumericalCanaryFingerprint",
        "NumericalCanaryProbeSpec",
        "NumericalCanaryV3",
        "is_numerical_canary_enabled",
        "load_pinned_fingerprint",
        "resolve_golden_prompt_tokens",
    ),
    "models.inkling2_small.serving.context_chunk_dedup": (
        "CacheBreakpointHint",
        "DedupedBlockRecord",
        "DeduplicationResult",
        "IntraSessionBlockDeduplicatorV3",
        "extract_cache_control_breakpoints",
    ),
    "models.inkling2_small.serving.memory_pressure_governor": (
        "GovernorDirectiveV3",
        "MemoryTelemetrySample",
        "PRESSURE_STATES",
        "UnifiedMemoryPressureGovernorV3",
        "probe_linux_host_memory_and_vmas",
    ),
    "models.inkling2_small.serving.multi_wave_e2e_harness": (
        "MultiWaveServingHarnessV3",
        "MultiWaveVerificationReportV3",
        "PhaseCheckResult",
        "format_e2e_report_markdown",
    ),
    "models.inkling2_small.serving.compile_cache_manifest": (
        "ABIEnvironmentSpec",
        "ShapeDispatchCheck",
        "WarmupCoverageAuditorV3",
        "XLAShapeDescriptor",
        "build_expected_serving_shape_matrix",
    ),
    "models.inkling2_small.serving.deterministic_replay_verifier": (
        "DistributionAuditResult",
        "LeviathanDistributionVerifierV3",
        "LogitDriftAuditResult",
        "QuantizedKVLogitDriftAuditorV3",
        "compute_categorical_tvd",
        "compute_logit_kl_and_agreement",
    ),
    "models.inkling2_small.serving.spot_fleet_autoscaler": (
        "AutoscalerDecisionV3",
        "ReplicaPoolEntry",
        "ScaleDrainAction",
        "SpotFleetAutoscalerV3",
    ),
    "models.inkling2_small.serving.streaming_backpressure_mux": (
        "AdaptiveSSETokenCoalescerV3",
        "BoundedBackpressureStreamV3",
        "StreamBackpressureStats",
        "merge_stream_delta_dicts",
    ),
    "models.inkling2_small.serving.adaptive_chunked_prefill_planner": (
        "PrefillCandidate",
        "PrefillDispatchPlanV3",
        "RooflineChunkedPrefillPlannerV3",
    ),
    "models.inkling2_small.serving.agent_loop_circuit_breaker": (
        "AgentToolLoopBreakerV3",
        "ToolLoopVerdictV3",
        "ToolTurnFingerprint",
        "extract_tool_turn_fingerprints",
    ),
    "models.inkling2_small.serving.fleet_proxy_gateway": (
        "FleetGatewayStateV3",
        "UpstreamResponse",
        "build_fleet_gateway_app",
    ),
    "models.inkling2_small.serving.prefix_warmup_replayer": (
        "BackgroundPrefixPinReplayerV3",
        "PrefixReplayJob",
        "ReplayTickResult",
    ),
    "models.inkling2_small.serving.request_hedging_circuit_breaker": (
        "HedgeBudgetTokenBucketV3",
        "HedgeDecision",
        "ReplicaCircuitSnapshot",
        "TailLatencyHedgerAndBreakerV3",
    ),
    "models.inkling2_small.serving.rolling_upgrade_orchestrator": (
        "ReplicaUpgradeTarget",
        "RollingUpgradeOrchestratorV3",
        "UpgradeRolloutStatusV3",
        "UpgradeStepActionV3",
    ),
    "models.inkling2_small.serving.session_checkpoint_bundle": (
        "CrossUpgradeWarmStateBundleV3",
        "MAGIC_WARM_STATE",
        "PortablePinRecord",
        "PortableTenantSpanRecord",
        "PortableTurnContinuityRecord",
        "WarmStateImportSummary",
    ),
    "models.inkling2_small.serving.client_disconnect_reclaimer": (
        "CancellationSalvageResult",
        "DisconnectSalvageCoordinatorV3",
    ),
    "models.inkling2_small.serving.dspark_calibration_monitor": (
        "DSparkNetSpeedupGuardV3",
        "DSparkRoutingDecision",
    ),
    "models.inkling2_small.serving.fleet_ops_cli": (
        "OPS_SUBCOMMANDS",
        "build_fleet_ops_parser",
        "is_ops_subcommand",
        "run_fleet_ops_command",
    ),
    "models.inkling2_small.serving.full_stack_benchmark_suite": (
        "FullStackBenchmarkSuiteV3",
        "FullStackScorecardV3",
        "SubsystemBenchmarkRow",
        "compare_scorecards",
        "format_scorecard_markdown",
    ),
    "models.inkling2_small.serving.gateway_hedged_handoff_e2e": (
        "FleetE2EPhaseResult",
        "FullFleetControlPlaneHarnessV3",
        "FullFleetVerificationReportV3",
        "format_fleet_e2e_markdown",
    ),
    "models.inkling2_small.serving.gcs_r2_model_pack_cache": (
        "ArtifactDescriptor",
        "ChunkCacheStats",
        "VerifiedRangeChunkCacheV3",
    ),
    "models.inkling2_small.serving.gguf_checkpoint_integrity": (
        "GGUFTensorEntry",
        "IntegrityAuditReportV3",
        "ModelArtifactIntegrityAuditorV3",
        "audit_scale_array_health",
        "parse_gguf_header_and_tensor_table",
    ),
    "models.inkling2_small.serving.kv_fragmentation_defrag": (
        "ContiguousRunKVAllocatorV3",
        "DefragTickPlanV3",
        "IdleKVDefragPlannerV3",
        "PageRelocationMove",
        "measure_page_table_contiguity",
    ),
    "models.inkling2_small.serving.kv_cache_topology_inspector": (
        "AnonymizedPrefixBranchSummary",
        "KVCacheTopologyInspectorV3",
        "KVTopologyReportV3",
        "TierResidencyBreakdown",
        "format_topology_markdown",
    ),
    "models.inkling2_small.serving.kv_page_checksum_scrubber": (
        "KVPageIntegrityScrubberV3",
        "PageIntegrityRecord",
        "ScrubTickSummaryV3",
        "ScrubVerificationResult",
        "compute_kv_arrays_fingerprint",
    ),
    "models.inkling2_small.serving.kv_nvme_compaction_gc": (
        "MAGIC_KVPACK",
        "NVMeKVStorageCompactorV3",
        "OrphanSweepResultV3",
        "SlabCompactionResultV3",
        "SlabEntryRef",
    ),
    "models.inkling2_small.serving.logprobs_calibration_streamer": (
        "EmittedTokenLogprobEntry",
        "SequenceConfidenceSummaryV3",
        "StreamingLogprobsAssemblerV3",
        "TopTokenLogprob",
        "compute_topk_logprobs_from_logits",
    ),
    "models.inkling2_small.serving.multi_turn_session_affinity_predictor": (
        "AgentThinkTimePredictorV3",
        "ParkedSessionWatchEntry",
        "PrePromotionRecommendation",
        "classify_turn_pause_category",
    ),
    "models.inkling2_small.serving.prompt_cache_savings_reporter": (
        "PromptCacheHitAttribution",
        "PromptCacheSavingsLedgerV3",
        "compute_prompt_cache_attribution",
        "format_anthropic_usage_dict",
        "format_openai_usage_dict",
    ),
    "models.inkling2_small.serving.request_admission_token_estimator": (
        "PreTokenizationContextGuardV3",
        "TokenBoundEstimate",
    ),
    "models.inkling2_small.serving.structured_json_schema_sampler": (
        "CompiledResponseSchemaV3",
        "ResponseFormatJumpDrafterV3",
        "SchemaValidationVerdict",
        "parse_openai_response_format",
        "validate_json_against_schema",
    ),
    "models.inkling2_small.serving.live_slo_autotune_loop": (
        "ClosedLoopServingGovernorV3",
        "ControlTickInputsV3",
        "UnifiedControlPlanV3",
    ),
    "models.inkling2_small.serving.moe_expert_load_tracker": (
        "BalancedPlacementPlanV3",
        "EP4ExpertLoadAnalyzerV3",
        "LayerSkewMetrics",
        "compute_balanced_ep_permutation",
    ),
    "models.inkling2_small.serving.multi_tenant_quota_ledger": (
        "QuotaCheckVerdict",
        "TenantCostLedgerV3",
        "TenantQuotaPolicyV3",
        "compute_weighted_tpu_units",
    ),
    "models.inkling2_small.serving.token_budget_reasoning_governor": (
        "LoopDetectionVerdict",
        "ReasoningBudgetPolicyV3",
        "ReasoningStepDirective",
        "TokenBudgetReasoningGovernorV3",
        "detect_trailing_token_loop",
    ),
    "models.inkling2_small.serving.batch_sampling_entropy_governor": (
        "AdaptiveSamplingFilterV3",
        "SamplingParamsV3",
        "apply_penalties_and_filters_topk",
        "parse_request_sampling_params",
    ),
    "models.inkling2_small.serving.offline_batch_idle_filler": (
        "BatchItemSpec",
        "BatchJobSummaryV3",
        "OfflineBatchIdleSpoolerV3",
        "compute_batch_prefix_group_key",
    ),
    "models.inkling2_small.serving.parallel_fork_beam_planner": (
        "CandidateBranchOutcome",
        "ForkExecutionPlanV3",
        "ParallelSampleForkCoordinatorV3",
    ),
    "models.inkling2_small.serving.waves_11_17_e2e_integration": (
        "ExtendedFleetGovernanceHarnessV3",
        "ExtendedGovernanceReportV3",
        "GovernancePhaseResult",
        "format_governance_e2e_markdown",
    ),
    "models.inkling2_small.serving.fleet_capacity_replay_simulator": (
        "DiscreteEventFleetSimulatorV3",
        "FleetTopologyConfigV3",
        "SimulatedRequestSpec",
        "SimulationReportV3",
        "format_simulation_comparison_markdown",
    ),
    "models.inkling2_small.serving.ici_link_straggler_detector": (
        "GrayFailureVerdictV3",
        "ICIStragglerAndJitterMonitorV3",
        "ShapeStepSample",
    ),
    "models.inkling2_small.serving.openai_responses_stateful_bridge": (
        "ResolvedResponsesTurnV3",
        "StatefulResponsesBridgeV3",
        "StoredResponseRecord",
    ),
    "models.inkling2_small.serving.adaptive_compile_warmup_prioritizer": (
        "ColdCompileShieldDecision",
        "ShapeCompileTelemetry",
        "TrafficDrivenWarmupPrioritizerV3",
    ),
    "models.inkling2_small.serving.multi_replica_kv_directory": (
        "FleetKVPageDirectoryV3",
        "PeerKVMatchCandidate",
        "ReplicaKVDigestV3",
    ),
    "models.inkling2_small.serving.sse_responses_event_streamer": (
        "ResponsesSSEFrame",
        "ResponsesStreamAssemblerV3",
    ),
    "models.inkling2_small.serving.waves_16_18_e2e_harness": (
        "Wave18PhaseResult",
        "Waves16To18RuntimeHarnessV3",
        "Waves16To18VerificationReportV3",
        "format_waves_16_18_markdown",
    ),
    "models.inkling2_small.serving.anthropic_prompt_cache_breakpoints": (
        "AnthropicCacheBreakpointPlannerV3",
        "AnthropicCacheUsageBreakdownV3",
        "CacheBreakpointSpecV3",
        "ResolvedBreakpointTokenPlanV3",
    ),
    "models.inkling2_small.serving.fleet_kv_aware_router_bridge": (
        "KVAwareRoutePlanV3",
        "KVAwareSpilloverCoordinatorV3",
    ),
    "models.inkling2_small.serving.multi_source_draft_arbitrator": (
        "BatchArbitrationPlanV3",
        "MultiSourceDraftArbitratorV3",
        "SlotDraftCandidate",
    ),
    "models.inkling2_small.serving.tool_call_schema_healer": (
        "DeterministicToolCallHealerV3",
        "ToolCallAuditOutcome",
    ),
    "models.inkling2_small.serving.anthropic_count_tokens_endpoint": (
        "AnthropicCountTokensPlannerV3",
        "CountTokensResultV3",
        "normalize_count_tokens_body",
    ),
    "models.inkling2_small.serving.spot_preemption_live_evacuator": (
        "EvacuableSessionCandidate",
        "EvacuationPlanV3",
        "SpotPreemptionEvacuatorV3",
    ),
    "models.inkling2_small.serving.streaming_stop_sequence_holdback": (
        "StopHoldbackResult",
        "StreamingStopSequenceHoldbackV3",
    ),
    "models.inkling2_small.serving.waves_19_20_e2e_harness": (
        "Wave20PhaseResult",
        "Waves19To20RuntimeHarnessV3",
        "Waves19To20VerificationReportV3",
        "format_waves_19_20_markdown",
    ),
    "models.inkling2_small.serving.quest_page_budget_calibrator": (
        "AdaptiveQuestBudgetCalibratorV3",
        "COMPILED_QUEST_PAGE_BUCKETS",
        "QuestBudgetDecisionV3",
    ),
    "models.inkling2_small.serving.utf8_byte_piece_and_surrogate_healer": (
        "StreamingUTF8AndSurrogateHealerV3",
        "UTF8StreamChunkResult",
        "sanitize_utf8_text_strict",
    ),
    "models.inkling2_small.serving.waves_21_spot_and_protocol_e2e": (
        "Wave21PhaseResult",
        "Wave21ProtocolAndEvacuationHarnessV3",
        "Wave21VerificationReportV3",
        "format_wave_21_markdown",
    ),
    "models.inkling2_small.serving.adaptive_kv_quant_precision_router": (
        "HybridKVPrecisionRouterV3",
        "KVPrecisionDecisionV3",
    ),
    "models.inkling2_small.serving.request_idempotency_deduplicator": (
        "IdempotencyAcquireResultV3",
        "IdempotencySingleflightRegistryV3",
    ),
    "models.inkling2_small.serving.sse_anthropic_thinking_signature_codec": (
        "ThinkingBlockSignatureCodecV3",
        "VerifiedThinkingTurnSummary",
    ),
    "models.inkling2_small.serving.anthropic_message_batches_bridge": (
        "AnthropicMessageBatchesAdapterV3",
    ),
    "models.inkling2_small.serving.fleet_capacity_cli_runner": (
        "WORKLOAD_PRESETS",
        "build_default_candidate_topologies",
        "build_preset_trace",
        "load_trace_jsonl",
        "parse_trace_jsonl",
        "run_capacity_study",
    ),
    "models.inkling2_small.serving.openai_legacy_completions_fim_bridge": (
        "LegacyCompletionsAndFIMBridgeV3",
        "ResolvedCompletionRequestV3",
    ),
    "models.inkling2_small.serving.qos_aging_admission_queue": (
        "PoppedAdmissionDecisionV3",
        "QueuedAdmissionTicketV3",
        "StarvationFreeQoSAdmissionQueueV3",
    ),
    "models.inkling2_small.serving.waves_22_23_e2e_harness": (
        "Wave23PhaseResult",
        "Waves22To23RuntimeHarnessV3",
        "Waves22To23VerificationReportV3",
        "format_waves_22_23_markdown",
    ),
    "models.inkling2_small.serving.prefix_cache_hot_key_replication_advisor": (
        "HotPrefixReplicationPlanV3",
        "PrefixWarmHintV3",
        "SelectivePrefixReplicationControllerV3",
    ),
    "models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket": (
        "MultiDimensionalRateLimiterV3",
        "RateLimitDecisionV3",
        "TenantRateLimitQuotaV3",
    ),
    "models.inkling2_small.serving.tool_choice_and_parallel_calls_governor": (
        "NormalizedToolChoicePlanV3",
        "PostprocessedToolTurnV3",
        "ToolChoiceAndParallelGovernorV3",
        "ToolChoiceConstraintError",
    ),
    "models.inkling2_small.serving.waves_24_e2e_harness": (
        "Wave24PhaseResult",
        "Waves24RuntimeHarnessV3",
        "Waves24VerificationReportV3",
        "format_wave_24_markdown",
    ),
    "models.inkling2_small.serving.adaptive_sse_frame_coalescer": (
        "AdaptiveSSECoalescerPolicyV3",
        "AdaptiveSSEStreamBufferV3",
        "CoalescedSSEFlushV3",
    ),
    "models.inkling2_small.serving.protocol_message_canonicalizer": (
        "CanonicalizedTranscriptV3",
        "ProtocolMessageCanonicalizerV3",
        "UnsupportedModalityError",
    ),
    "models.inkling2_small.serving.response_format_and_json_healer": (
        "NormalizedResponseFormatPlanV3",
        "ResponseFormatAndJSONCoordinatorV3",
        "ResponseFormatValidationError",
        "ValidatedStructuredOutputV3",
    ),
    "models.inkling2_small.serving.waves_25_e2e_harness": (
        "Wave25PhaseResult",
        "Waves25RuntimeHarnessV3",
        "Waves25VerificationReportV3",
        "format_wave_25_markdown",
    ),
    "models.inkling2_small.serving.anthropic_document_citations_bridge": (
        "AnthropicDocumentAndCitationsBridgeV3",
        "NormalizedDocumentSourceV3",
    ),
    "models.inkling2_small.serving.canary_rollout_step_controller": (
        "CanaryControllerDecisionV3",
        "CanaryRampStageSpecV3",
        "CanaryRolloutControllerV3",
        "ClosedLoopCanaryRolloutControllerV3",
        "DEFAULT_RAMP_STAGES",
    ),
    "models.inkling2_small.serving.conversation_compaction_advisor": (
        "CompactionAdvisoryV3",
        "ConversationCompactionAdvisorV3",
    ),
    "models.inkling2_small.serving.logit_bias_and_token_mask_compiler": (
        "CompiledLogitBiasPlanV3",
        "LogitBiasCompilerV3",
        "LogitBiasValidationError",
    ),
    "models.inkling2_small.serving.request_deadline_and_timeout_budget": (
        "DeadlineBudgetPropagatorV3",
        "PrefillDeadlineVerdictV3",
        "RequestDeadlineBudgetV3",
    ),
    "models.inkling2_small.serving.w3c_traceparent_and_genai_spans": (
        "CompletedGenAISpanV3",
        "GenAITracePropagatorAndRecorderV3",
        "W3CTraceContextV3",
        "W3CTraceparentAndGenAISpanRecorderV3",
    ),
    "models.inkling2_small.serving.waves_26_e2e_harness": (
        "Wave26PhaseResult",
        "Waves26RuntimeHarnessV3",
        "Waves26VerificationReportV3",
        "format_wave_26_markdown",
    ),
    "models.inkling2_small.serving.waves_27_e2e_harness": (
        "Wave27PhaseResult",
        "Waves27RuntimeHarnessV3",
        "Waves27VerificationReportV3",
        "format_wave_27_markdown",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _LAZY_EXPORTS.items() for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE)


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
