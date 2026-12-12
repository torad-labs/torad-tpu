"""Run the production governance paths on synthetic turns and CPU-resident KV.

Only edge inputs are simulated: token IDs, time, tier storage and replica
observations. No model, TPU, external service or socket is needed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
import struct
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence

import ml_dtypes
import numpy as np

from torad_tpu.api.loops import AgentToolLoopBreakerV3
from torad_tpu.models.inkling2_small.loader.integrity import ModelArtifactIntegrityAuditorV3
from torad_tpu.observability.topology import KVCacheTopologyInspectorV3, format_topology_markdown
from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
from torad_tpu.scheduler.policy.quota import TenantCostLedgerV3, TenantQuotaPolicyV3
from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3
from torad_tpu.cache.offload.nvme import NVMeKVTierV3
from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.observability.prometheus import StatefulFleetAlertEvaluatorV3, merge_prometheus_text_blocks
from torad_tpu.observability.savings import (
    PromptCacheSavingsLedgerV3,
    compute_prompt_cache_attribution,
    format_anthropic_usage_dict,
    format_openai_usage_dict,
)
from torad_tpu.api.estimation import PreTokenizationContextGuardV3
from tools.fleet_ops.upgrade import ReplicaUpgradeTarget, RollingUpgradeOrchestratorV3
from torad_tpu.engine.sessions.parking import TurnAwarePrefixCacheV3
from torad_tpu.api.schema import ResponseFormatJumpDrafterV3, parse_openai_response_format
from torad_tpu.cache.offload.tiers import KVPage, TieredKVManagerV3
from torad_tpu.scheduler.policy.budget import ReasoningBudgetPolicyV3, TokenBudgetReasoningGovernorV3


@dataclass(frozen=True)
class GovernancePhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class ExtendedGovernanceReportV3:
    passed: bool
    phases: tuple[GovernancePhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _tool_turns(start: int, stop: int) -> list[dict[str, Any]]:
    messages = []
    for index in range(start, stop):
        name = ("Read", "Grep")[index % 2]
        call_id = f"tool-{index}"
        messages.extend((
            {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function",
                                                "function": {"name": name, "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": f"response from {name}"},
        ))
    return messages


class _CharacterTokenizer:
    """A reversible tokenizer edge for the schema drafting state machine."""

    def encode(self, text: str) -> list[int]:
        return list(map(ord, text))

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(map(chr, token_ids))


def _arrays(page: KVPage) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return page.k, page.v, page.k_scales, page.v_scales


def _gguf_fixture() -> bytes:
    names = (b"token_embd.weight", b"output_norm.weight", b"blk.0.ffn_gate.weight")
    key = b"inkling.block_count"
    header = b"GGUF" + struct.pack("<IQQ", 3, len(names), 1)
    header += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 1)
    for index, name in enumerate(names):
        # A one-element F32 tensor at each 32-byte aligned offset.
        header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 1, 0, index * 32)
    return header + bytes((-len(header)) % 32 + 32 * (len(names) - 1) + 4)


def _step(planner: RollingUpgradeOrchestratorV3, action: str, target: str | None, **observations):
    step = planner.next_step(**observations)
    _require((step.action, step.target_replica_id) == (action, target),
             f"expected {action} for {target}, got {step.action} for {step.target_replica_id}: {step.reason}")
    return step


class _Scenario:
    def __init__(self, seed: int, root: Path):
        self.rng = random.Random(seed)
        self.root = root
        self.now = 0.0
        self.tenant = "governance-test"
        self.completion_budget = 0
        self.page_count = 0
        self.promoted_count = 0

    def clock(self) -> float:
        return self.now

    def admission_quota_and_loop_safety(self) -> dict[str, Any]:
        guard = PreTokenizationContextGuardV3(max_context=128)
        oversize = " previous transcript" * 120
        rejected = guard.estimate([{"role": "user", "content": oversize}])
        compacted = guard.estimate([{"role": "user", "content": oversize + (
            "\nYour task is to create a detailed summary of this conversation"
        )}])
        _require(rejected.guaranteed_over_context, "oversize transcript was not rejected")
        _require(compacted.is_compaction and not compacted.guaranteed_over_context
                 and compacted.strict_lower_bound_tokens >= 128,
                 "oversize compaction did not bypass early rejection")

        request = [{"role": "user", "content": "Please prepare a repair plan for these pages. " * 3}]
        loop = AgentToolLoopBreakerV3()
        history = request + _tool_turns(0, 6)
        warning = loop.evaluate_messages(history)
        warned = loop.apply_warning_if_needed(history, warning)
        _require((warning.action, warning.detected_period, warning.repeat_count) == ("inject_loop_warning", 2, 3)
                 and warned[:-1] == history and warned[-1] == {"role": "developer", "content": warning.warning_nudge},
                 "three oscillations did not append only a tail warning")
        rejection = loop.evaluate_messages(warned + _tool_turns(6, 12))
        _require((rejection.action, rejection.detected_period, rejection.repeat_count) == ("reject_runaway_loop", 2, 6),
                 "six oscillations did not reject the request")

        estimated = guard.estimate(request)
        _require(not estimated.guaranteed_over_context, "ordinary request failed context admission")
        ledger = TenantCostLedgerV3(TenantQuotaPolicyV3(
            soft_units_per_window=60, hard_units_per_window=120,
            burst_credit_max_units=0, decode_token_weight=2,
        ), clock=self.clock)
        budget = 32

        def reserve():
            return ledger.check_and_reserve(
                self.tenant, estimated_uncached_tokens=estimated.estimated_tokens,
                estimated_decode_tokens=budget,
            )

        key, soft = reserve()
        _require(key is not None and soft.allowed and soft.downgraded and soft.effective_qos_tier == "background",
                 f"first reservation did not downgrade QoS: {soft.reason}")
        denied_key, hard = reserve()
        _require(denied_key is None and not hard.allowed and hard.status_code == 429
                 and hard.reason == "hard_quota_exceeded",
                 "hard quota did not reject a second reservation")

        attribution = compute_prompt_cache_attribution(
            13, matched_cached_tokens=4, page_size=4, turn_parking_enabled=False,
            hit_source="tier2_host_ddr5",
        )
        savings = PromptCacheSavingsLedgerV3()
        savings.record(self.tenant, attribution)
        opens = format_openai_usage_dict(attribution, budget, reasoning_tokens=4)
        anth = format_anthropic_usage_dict(attribution, budget)
        read = anth["cache_read_input_tokens"]
        created = anth["cache_creation_input_tokens"]
        uncached = anth["input_tokens"]
        _require((read, created, uncached) == (4, 8, 1) and read + created + uncached == opens["prompt_tokens"]
                 and opens["prompt_tokens_details"]["cached_tokens"] == read
                 and opens["total_tokens"] == opens["prompt_tokens"] + anth["output_tokens"],
                 "protocols disagree on prompt/cache/decode token partition")
        tenant = savings.tenant_report(self.tenant)
        _require(tenant["by_hit_source"]["tier2_host_ddr5"]["cached_read_tokens"] == read
                 and savings.stats()["total_prompt_tokens"] == opens["prompt_tokens"],
                 "savings ledger did not record the tenant and fleet cache hit")
        actual = ledger.reconcile_completed(
            self.tenant, key, actual_uncached_tokens=created + uncached,
            actual_cached_tokens=read, actual_decode_tokens=anth["output_tokens"],
        )
        reconciled = ledger.tenant_summary(self.tenant)
        _require(math.isclose(actual, 73.2) and actual < soft.estimated_units
                 and reconciled["window_units_used"] == actual and reconciled["window_requests"] == 1,
                 "completion did not replace the sole accepted reservation with actual weighted usage")
        self.completion_budget = opens["completion_tokens"]
        stats = guard.stats()
        return {
            "context_rejections": stats["early_rejections_400"],
            "compaction_bypasses": stats["compaction_bypasses"],
            "tool_warning_repeats": warning.repeat_count,
            "tool_rejection_repeats": rejection.repeat_count,
            "quota_soft_tier": soft.effective_qos_tier, "quota_hard_status": hard.status_code,
            "quota_reserved_units": soft.estimated_units, "quota_reconciled_units": actual,
            "openai_prompt_tokens": opens["prompt_tokens"], "openai_cached_tokens": read,
            "openai_completion_tokens": self.completion_budget,
            "anthropic_cache_read_tokens": read,
            "anthropic_cache_creation_tokens": created, "anthropic_uncached_input_tokens": uncached,
        }

    def reasoning_and_schema_generation(self) -> dict[str, Any]:
        thinking, end, answer = 200_005, 200_010, 200_004
        governor = TokenBudgetReasoningGovernorV3(ReasoningBudgetPolicyV3(
            max_tokens=self.completion_budget, min_answer_headroom_tokens=8,
            hard_thinking_cap_tokens=4, loop_min_total_tokens=8,
        ), thinking_start_token_id=thinking, end_message_token_id=end, next_block_prefix_token_ids=(answer,))
        before_cap = governor.observe_tokens((thinking, 10, 11, 12))
        closure = governor.observe_tokens((13,))
        _require(before_cap.action == "continue" and closure.action == "close_thinking_now"
                 and closure.forced_transition_tokens == (end, answer)
                 and closure.thinking_tokens_used == 4 and closure.thinking_budget_remaining == 0,
                 "thinking was not closed at its cap with the answer transition")
        governor.observe_tokens(closure.forced_transition_tokens)
        looping = governor.observe_tokens((22, 23) * 4)
        _require(looping.action == "abort_repetition_loop" and looping.loop_verdict is not None
                 and looping.loop_verdict.period == 2, "repetitive decode tail was not stopped")

        schema = parse_openai_response_format({"type": "json_schema", "json_schema": {
            "name": "kv_repair", "strict": True, "schema": {
                "type": "object", "properties": {"op": {"const": "promote"}, "pages": {"const": 1}},
                "required": ["op", "pages"], "additionalProperties": False,
            },
        }})
        _require(schema is not None and schema.strict, "strict response format did not compile")
        tokenizer = _CharacterTokenizer()
        drafter = ResponseFormatJumpDrafterV3(tokenizer, schema, draft_k=7)
        accepted = []
        remaining = self.completion_budget - closure.thinking_tokens_used
        while len(accepted) < remaining and not drafter.is_complete_root_json():
            proposed = drafter.propose_jump_forward()
            _require(bool(proposed) and len(proposed) <= remaining - len(accepted),
                     "deterministic schema keys and values did not fit the answer budget")
            accepted.extend(proposed)
            drafter.observe_content_tokens(proposed)
        verdict = drafter.finalize_and_validate()
        _require(drafter.is_complete_root_json() and not drafter.propose_jump_forward()
                 and verdict.valid and verdict.parsed_value == {"op": "promote", "pages": 1},
                 f"draft did not produce the strict KV repair plan: {verdict.errors}")

        invalid = ResponseFormatJumpDrafterV3(tokenizer, schema)
        invalid.observe_content_text('{"op":"promote","pages":1,"extra":0}')
        bad = invalid.finalize_and_validate()
        _require(not bad.valid, "strict schema admitted an unexpected key")
        self.page_count = verdict.parsed_value["pages"]
        return {
            "reasoning_budget_tokens": self.completion_budget,
            "thinking_closed_at_tokens": closure.thinking_tokens_used,
            "decode_loop_period": looping.loop_verdict.period,
            "schema_jump_tokens": len(accepted),
            "schema_validated": verdict.valid,
            "schema_rejected_extra_key": not bad.valid,
            "schema_page_count": self.page_count,
        }

    def kv_integrity_topology_and_jit_promotion(self) -> dict[str, Any]:
        private_prompt = "synthetic-private-governance-prompt"
        private_session = "synthetic-private-governance-session"
        tokens = (1712021181, 1712021182, 1712021183, 1712021184)
        prefix = TurnAwarePrefixCacheV3(page_size=4, clock=self.clock, compact_snapshots=False)
        root_hash, = prefix.compute_page_hashes(tokens)
        good, flipped, nonfinite = (self.rng.randbytes(32) for _ in range(3))
        k = np.array([self.rng.randrange(16) for _ in range(8)], dtype=np.int8).reshape(1, 1, 1, 4, 2)
        scales = np.ones((1, 1, 1, 4), dtype=ml_dtypes.bfloat16)
        healthy = KVPage(k=k, v=k.copy(), k_scales=scales, v_scales=scales.copy())
        bitflip = k.copy()
        bitflip.flat[0] ^= 1
        nan = scales.copy()
        nan.flat[0] = float("nan")

        scrubber = KVPageIntegrityScrubberV3(min_rescrub_interval_s=1, clock=self.clock)
        inspector = KVCacheTopologyInspectorV3(clock=self.clock)
        with NVMeKVTierV3(self.root / "kv", clock=self.clock) as disk, TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=1, page_size=4, head_dim=2,
            max_hbm_pages=3, max_host_pages=3, use_pinned_host=False, nvme_tier=disk, clock=self.clock,
        ) as manager:
            pinned = manager.insert_page(root_hash, healthy, pinned=True)
            prefix.commit_completed_turn(tokens, [pinned], release_caller_pins=True,
                                         boundary_snapshot=BoundarySnapshot(
                                             swa_state=private_prompt.encode(), boundary_tokens=4))
            manager.insert_page(good, healthy)
            _require(manager.demote_to_host(good), "the healthy repair candidate was not parked in DDR5")
            for digest, page in ((good, healthy), (flipped, replace(healthy, k=bitflip)),
                                 (nonfinite, replace(healthy, k_scales=nan))):
                scrubber.register_page(digest, *_arrays(healthy))
                disk.put_page(digest, page)

            def fetch(digest):
                saved = disk.get_page(digest)
                return None if saved is None else _arrays(saved[0])

            self.now += 1
            tick = scrubber.run_idle_scrub_tick(max_pages=3, fetch_page_arrays_fn=fetch,
                                                on_corrupt_evict_fn=disk.delete_page)
            corrupted = {flipped, nonfinite}
            _require(tick.checked_pages == 3 and tick.healthy_pages == 1
                     and set(tick.corrupted_pages) == corrupted and scrubber.stats()["read_errors"] == 0
                     and all(scrubber.is_quarantined(digest) and not disk.has_page(digest) for digest in corrupted)
                     and disk.has_page(good), "idle scrub did not quarantine and evict both bad NVMe payloads")

            snapshot = inspector.inspect(prefix_cache=prefix, tiered_kv=manager,
                                         active_session_page_tables={private_session: (pinned,)})
            before = snapshot.tier_residency
            _require((before.hbm_cached_pages, before.hbm_pinned_pages, before.host_ddr5_pages,
                      before.nvme_disk_pages, before.mirrored_host_and_nvme) == (1, 1, 1, 1, 1),
                     f"post-quarantine tier membership was wrong: {before}")
            _require(bool(snapshot.hot_branches) and snapshot.max_prefix_depth_tokens == len(tokens),
                     "topology did not inspect the populated prefix")
            payloads = json.dumps(asdict(snapshot)), format_topology_markdown(snapshot)
            leaks = sum(secret in payload for payload in payloads for secret in (
                private_prompt, private_session, *(str(token) for token in tokens), root_hash.hex(), good.hex(),
            ))
            _require(not leaks, "topology output disclosed private prompt, session, token or page identifiers")

            predictor = AgentThinkTimePredictorV3(clock=self.clock, max_history_per_bucket=4)
            observed_pause = float(self.rng.randrange(18, 25))
            for _ in range(4):
                predictor.record_turn_completed("training", tenant_id=self.tenant, assistant_tool_names=("Bash",))
                self.now += observed_pause
                _require(predictor.record_next_turn_arrived("training") == observed_pause,
                         "the predictor did not observe the shell pause")
            candidates = tuple(digest for digest in (good, flipped, nonfinite)
                               if not scrubber.is_quarantined(digest))[:self.page_count]
            entry = predictor.record_turn_completed(private_session, tenant_id=self.tenant,
                                                    assistant_tool_names=("Bash",), page_hashes=candidates)
            free = int(manager.stats()["hbm_pages_free"])
            _require(entry.pause_category == "shell_exec" and entry.predicted_return_p50_s == observed_pause
                     and not predictor.recommend_jit_promotions(free_hbm_pages=free, hbm_reserve_pages=1),
                     "shell JIT recommendation ignored its trained arrival window")
            self.now += entry.predicted_return_p25_s - 1.5
            recommendations = predictor.recommend_jit_promotions(free_hbm_pages=free, hbm_reserve_pages=1)
            _require(len(recommendations) == 1 and recommendations[0].session_key == private_session
                     and recommendations[0].page_hashes == (good,)
                     and recommendations[0].seconds_until_predicted_p50 == 1.5,
                     "JIT did not select only the healthy page at the lead boundary")
            promoted = manager.promote_pages_to_hbm(recommendations[0].page_hashes)
            restored = manager.get_page(good)
            after = inspector.inspect(prefix_cache=prefix, tiered_kv=manager).tier_residency
            self.now += 1.5
            _require(predictor.record_next_turn_arrived(private_session) == observed_pause
                     and predictor.stats()["prediction_hits"] == 1
                     and not predictor.recommend_jit_promotions(free_hbm_pages=free, hbm_reserve_pages=1),
                     "arrival did not consume the watch and record a prediction hit")
            _require(len(promoted) == self.page_count and restored is not None
                     and all(np.array_equal(a, b) for a, b in zip(_arrays(healthy), _arrays(restored)))
                     and after.hbm_cached_pages == before.hbm_cached_pages + self.page_count
                     and after.mirrored_hbm_and_host == 1,
                     "selected page was not promoted bit-exactly into HBM")

        self.promoted_count = len(promoted)
        return {
            "scrub_checked_pages": tick.checked_pages,
            "quarantined_pages": len(tick.corrupted_pages),
            "evicted_corrupt_pages": len(corrupted),
            "topology_private_fields_exposed": leaks,
            "host_pages": before.host_ddr5_pages, "nvme_pages": before.nvme_disk_pages,
            "host_nvme_mirrors": before.mirrored_host_and_nvme,
            "hbm_pages_before": before.hbm_cached_pages, "hbm_pages_after": after.hbm_cached_pages,
            "learned_shell_p50_s": entry.predicted_return_p50_s,
            "observed_shell_pause_s": observed_pause, "jit_promoted_pages": self.promoted_count,
        }

    def artifact_preflight_upgrade_and_alerts(self) -> dict[str, Any]:
        good_path = self.root / "candidate.gguf"
        broken_path = self.root / "truncated.gguf"
        fixture = _gguf_fixture()
        good_path.write_bytes(fixture)
        broken_path.write_bytes(fixture[:20])
        auditor = ModelArtifactIntegrityAuditorV3(expected_num_layers=1)
        valid = auditor.audit_gguf_file(good_path)
        broken = auditor.audit_gguf_file(broken_path)
        _require(valid.passed and valid.tensor_count == 3 and not broken.passed and bool(broken.errors),
                 f"GGUF audit did not distinguish a valid candidate from truncation: {valid.errors}")

        replicas = (ReplicaUpgradeTarget("anchor", "old", is_anchor=True, active_requests=2),
                    ReplicaUpgradeTarget("spot", "old", active_requests=1))
        live = {replica.replica_id: replica for replica in replicas}

        def planner():
            return RollingUpgradeOrchestratorV3(
                replicas, target_version="new", min_healthy_replicas=2, clock=self.clock,
            )

        blocked = planner()
        _step(blocked, "preflight_artifact", None)
        blocked.record_preflight_result(broken.passed, errors=broken.errors)
        blocked_action = _step(blocked, "rollback_candidate", None)
        _require(not blocked_action.metadata["remove_candidate"] and not blocked.status().upgraded_replicas,
                 "failed artifact preflight allowed launch or cutover")

        def rollout(fail_anchor: bool):
            orchestrator = planner()
            _step(orchestrator, "preflight_artifact", None)
            orchestrator.record_preflight_result(valid.passed, errors=valid.errors)
            for target in ("spot", "anchor"):
                orchestrator.mark_step_completed(_step(orchestrator, "export_warm_state", target))
                orchestrator.mark_step_completed(_step(orchestrator, "boot_and_import_candidate", target))
                _step(orchestrator, "boot_and_import_candidate", target, warm_state_imported=False)
                # Feed in-process readiness evidence to the rollout planner, not a fake signed bundle.
                warm = self.promoted_count > 0 and self.promoted_count == self.page_count
                orchestrator.mark_step_completed(_step(
                    orchestrator, "cordon_and_drain_old", target, live_replicas=live, warm_state_imported=warm,
                ))
                _step(orchestrator, "wait_for_drain", target, live_replicas=live)
                if fail_anchor and target == "anchor":
                    rollback = _step(orchestrator, "rollback_candidate", target, candidate_healthy=False)
                    _require(rollback.metadata["remove_candidate"] and rollback.metadata["restore_old_routing"]
                             and rollback.metadata["canary_traffic_pct"] == 0,
                             "unhealthy Anchor did not roll back and restore old routing")
                    orchestrator.mark_step_completed(rollback)
                    status = orchestrator.status()
                    _require(status.phase == "rolled_back" and status.upgraded_replicas == ("spot",)
                             and not status.draining_replicas, "rollback did not preserve the completed Spot wave")
                    return status, rollback.metadata["restore_old_routing"]
                drained = {**live, target: replace(live[target], active_requests=0)}
                cutover = _step(orchestrator, "finalize_cutover", target, live_replicas=drained)
                _require(not cutover.metadata["force"], "healthy rollout forced retirement of active streams")
                orchestrator.mark_step_completed(cutover)
            _step(orchestrator, "complete", None)
            return orchestrator.status(), False

        completed, _ = rollout(False)
        rolled_back, routing_restored = rollout(True)
        _require(completed.upgraded_replicas == ("spot", "anchor"), "cutover order was not Spot-first")

        gauge_header = "# HELP canary_healthy Candidate health\n# TYPE canary_healthy gauge\n"
        health = {"spot": 1, "anchor": int(not routing_restored)}
        merged = merge_prometheus_text_blocks({
            target: gauge_header + f"canary_healthy {value}\n" for target, value in health.items()
        })
        samples = tuple(line for line in merged.splitlines() if line.startswith("canary_healthy{"))
        _require(merged.count("# HELP canary_healthy ") == merged.count("# TYPE canary_healthy ") == 1
                 and set(samples) == {'canary_healthy{replica="anchor"} 0', 'canary_healthy{replica="spot"} 1'},
                 "merged health metrics lost replica identity or duplicated family metadata")

        alerts = StatefulFleetAlertEvaluatorV3()
        _require(not alerts.evaluate_replica("spot", {"canary_healthy": health["spot"]}),
                 "healthy Spot opened an alert")
        pending = alerts.evaluate_replica("anchor", {"canary_healthy": health["anchor"]})
        _require(tuple(event.state for event in pending) == ("pending",) and not alerts.active_alerts(),
                 "a single breach should be pending, not firing")
        firing = alerts.evaluate_replica("anchor", {"canary_healthy": health["anchor"]})
        recovering = alerts.evaluate_replica("anchor", {"canary_healthy": int(routing_restored)})
        _require(tuple(event.state for event in firing) == ("firing",) and not recovering
                 and bool(alerts.active_alerts()), "alert did not require sustained breach and sustained recovery")
        resolved = alerts.evaluate_replica("anchor", {"canary_healthy": int(routing_restored)})
        transitions = tuple(event.state for event in (*pending, *firing, *resolved))
        _require(transitions == ("pending", "firing", "resolved") and not alerts.active_alerts(),
                 "restored Anchor routing did not resolve the alert after recovery")
        return {
            "artifact_valid": valid.passed, "artifact_tensor_count": valid.tensor_count,
            "truncated_artifact_rejected": not broken.passed, "failed_preflight_blocked": True,
            "cutover_order": completed.upgraded_replicas,
            "rollback_restored_old_routing": routing_restored,
            "rollback_kept_upgraded": rolled_back.upgraded_replicas,
            "prometheus_replica_samples": len(samples), "alert_transitions": transitions,
        }


class ExtendedFleetGovernanceHarnessV3:
    """Run all four phases with a fresh deterministic scenario each time."""

    def __init__(self, *, seed: int = 17):
        self.seed = seed

    def run_all_phases(self) -> ExtendedGovernanceReportV3:
        started = time.perf_counter()
        phases = []
        failed_phase = None
        with TemporaryDirectory(prefix="governance-e2e-") as directory:
            scenario = _Scenario(self.seed, Path(directory))
            for check in (
                scenario.admission_quota_and_loop_safety,
                scenario.reasoning_and_schema_generation,
                scenario.kv_integrity_topology_and_jit_promotion,
                scenario.artifact_preflight_upgrade_and_alerts,
            ):
                name = check.__name__
                if failed_phase is not None:
                    phases.append(GovernancePhaseResult(name, False, {}, f"Not run: {failed_phase} failed"))
                    continue
                try:
                    metrics = check()
                except Exception as exc:
                    failed_phase = name
                    phases.append(GovernancePhaseResult(name, False, {}, f"{type(exc).__name__}: {exc}"))
                else:
                    phases.append(GovernancePhaseResult(name, True, metrics))
        summary = {key: value for phase in phases for key, value in phase.metrics.items()}
        summary["phases_passed"] = sum(phase.passed for phase in phases)
        return ExtendedGovernanceReportV3(
            failed_phase is None, tuple(phases), (time.perf_counter() - started) * 1000, summary,
        )


def format_governance_e2e_markdown(report: ExtendedGovernanceReportV3) -> str:
    """Render the overall verdict and per-phase evidence as a Markdown table."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Waves 11–17 governance verification", "",
        f"**{status}** · {report.elapsed_ms:.2f} ms", "",
        "| Phase | Result | Evidence |", "| --- | --- | --- |",
    ]
    for phase in report.phases:
        evidence = phase.detail or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        evidence = " ".join(evidence.splitlines()).replace("|", r"\|")
        name = " ".join(phase.phase.splitlines()).replace("|", r"\|")
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {name} | {verdict} | {evidence} |")
    return "\n".join(lines) + "\n"
