"""Verify Wave 16–18 runtime paths with CPU fixtures and no network or TPU."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import blake2b
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import ml_dtypes
import numpy as np

from torad_tpu.scheduler.policy.entropy import (
    AdaptiveSamplingFilterV3,
    SamplingParamsV3,
    apply_penalties_and_filters_topk,
    parse_request_sampling_params,
)
from benchmarks.capacity import DiscreteEventFleetSimulatorV3, FleetTopologyConfigV3, SimulatedRequestSpec
from torad_tpu.observability.links import ICIStragglerAndJitterMonitorV3, ShapeStepSample
from torad_tpu.cache.offload.compaction import NVMeKVStorageCompactorV3
from torad_tpu.api.streaming.logprobs import StreamingLogprobsAssemblerV3, compute_topk_logprobs_from_logits
from torad_tpu.cache.offload.nvme import NVMeKVTierV3
from torad_tpu.scheduler.policy.offline import OfflineBatchIdleSpoolerV3, compute_batch_prefix_group_key
from torad_tpu.api.openai.state import StatefulResponsesBridgeV3
from torad_tpu.engine.speculation.branches import CandidateBranchOutcome, ParallelSampleForkCoordinatorV3
from torad_tpu.api.schema import parse_openai_response_format, validate_json_against_schema
from torad_tpu.cache.offload.tiers import KVPage


@dataclass(frozen=True)
class Wave18PhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class Waves16To18VerificationReportV3:
    passed: bool
    phases: tuple[Wave18PhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


_PROMPT_IDS = (90, 90, 90, 42, 43)
_LOOKUP_SCHEMA = {
    "type": "object", "properties": {"key": {"type": "string"}},
    "required": ["key"], "additionalProperties": False,
}


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _lease(spooler: OfflineBatchIdleSpoolerV3, *, active: int = 0, quiet: float = 0.5, slots: int = 4):
    return spooler.pop_dispatchable_items(
        active_interactive_count=active, pending_interactive_count=0,
        last_interactive_completed_age_s=quiet, free_slots=slots, free_hbm_ratio=0.75,
    )


def _page_matches(actual: KVPage, expected: KVPage) -> bool:
    return all(
        a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        for a, b in ((actual.k, expected.k), (actual.v, expected.v),
                     (actual.k_scales, expected.k_scales), (actual.v_scales, expected.v_scales))
    )


class _Run:
    def __init__(self, *, seed: int, root: Path):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.root = root
        self.now = 0.0
        self.winner: CandidateBranchOutcome | None = None
        self.winner_tokens: tuple[int, ...] = ()
        self.prefix_groups: tuple[str, ...] = ()
        self.recovered_groups: tuple[str, ...] = ()

    def clock(self) -> float:
        return self.now

    def sampling_fork_and_logprobs_selection(self) -> dict[str, Any]:
        params = parse_request_sampling_params({
            "temperature": 1.0, "top_p": 1.0, "min_p": 0.45,
            "repetition_penalty": 1.2, "frequency_penalty": 0.5, "presence_penalty": 1.0,
        })
        _require(isinstance(params, SamplingParamsV3) and params.has_custom_modifiers,
                 "request parser dropped the sampling controls")
        coordinator = ParallelSampleForkCoordinatorV3(page_size=4)
        plan = coordinator.plan_fork(
            "lookup", len(_PROMPT_IDS), n=4, temperature=params.temperature, base_seed=self.seed,
            free_slots=4, free_kv_pages=5, max_completion_tokens=2,
        )
        _require(plan.tpu_branches_to_run == len(set(plan.branch_seeds)) == 4
                 and plan.shared_aligned_pages == 1 and plan.extra_tail_pages_needed == 3,
                 "fork did not budget one shared page and four physical branches")

        schema = parse_openai_response_format({"type": "json_schema", "json_schema": {
            "name": "lookup_args", "strict": True, "schema": _LOOKUP_SCHEMA,
        }})
        pieces = {10: b'{"key":"notes"', 11: b'{"key":"docs"', 12: b'{"key":"tests"',
                  13: b'{"key":42', 14: b"}", 90: b"repeat", 91: b"low"}
        bonus_ids = np.array([14, 90, 91])
        bonus_logits = np.array([4.0, 4.8, -2.0])
        outcomes = []
        emitted_by_branch = []
        accepts = rejects = filtered = 0

        for branch, (seed, chosen_logit) in enumerate(zip(plan.branch_seeds, (3.2, 4.6, 4.0, 6.0))):
            target = branch + 10
            ids = np.array([target, 90, 91])
            logits = np.array([chosen_logit, 4.8, -2.0])
            kept, _ = apply_penalties_and_filters_topk(ids, logits, params, token_counts={90: 3})
            _require(kept.tolist() == [target], "penalties and min_p did not isolate the expected token")
            if branch == 0:
                unpenalized, _ = apply_penalties_and_filters_topk(
                    ids, logits, params, token_counts={},
                )
                no_min_p, _ = apply_penalties_and_filters_topk(
                    ids, logits, replace(params, min_p=0), token_counts={90: 3},
                )
                _require(unpenalized.tolist() == [90] and len(no_min_p) == 3,
                         "sampling fixture did not distinguish penalties from min_p")
                filtered = len(no_min_p) - len(kept)

            sampler = AdaptiveSamplingFilterV3(
                params, prompt_tokens=_PROMPT_IDS, include_prompt_in_penalties=True,
                rng=np.random.default_rng(seed),
            )
            draft = target if branch % 2 == 0 else 90
            verified = sampler.verify_draft_chain_exact(
                (draft,), np.stack((ids, bonus_ids)), np.stack((logits, bonus_logits)),
                draft_probs=(1.0,),
            )
            if draft == target:
                _require(verified == (target, 14), "accepted draft did not emit the bonus token")
                tokens = verified
                accepts += 1
            else:
                _require(verified == (target,), "rejected draft leaked into the emitted sequence")
                tokens = (*verified, sampler.sample_one(bonus_ids, bonus_logits))
                _require(tokens[-1] == 14, "rejection path did not resume correct sampling")
                rejects += 1

            assembler = StreamingLogprobsAssemblerV3(pieces.__getitem__, top_logprobs=2)
            for chosen, row_ids, row_logits in zip(tokens, (ids, bonus_ids), (logits, bonus_logits)):
                entry = assembler.append_step(chosen, row_ids, row_logits, temperature=params.temperature)
                lp, _, _, _ = compute_topk_logprobs_from_logits(
                    chosen, row_ids, row_logits, temperature=params.temperature, top_k_return=2,
                )
                delta = assembler.to_openai_delta_logprobs(entry)["content"][0]
                _require(math.isclose(delta["logprob"], lp) and len(delta["top_logprobs"]) == 2,
                         "streamed confidence did not match the calibrated logits")
            confidence = assembler.summarize_confidence()
            final = assembler.to_openai_final_logprobs()["content"]
            _require(confidence.token_count == len(final) == len(tokens),
                     "the final response lost streamed token confidence")
            text = b"".join(pieces[token] for token in tokens).decode("utf-8")
            valid = validate_json_against_schema(text, schema).valid
            emitted_by_branch.append(tokens)
            outcomes.append(CandidateBranchOutcome(
                branch, text, completion_tokens=len(tokens), mean_logprob=confidence.mean_logprob,
                schema_valid=valid,
            ))

        winner = coordinator.select_best_candidate(outcomes)
        raw_best = max(outcomes, key=lambda outcome: outcome.mean_logprob)
        _require(winner.choice_index == 1 and raw_best.choice_index == 3 and not raw_best.schema_valid
                 and sum(outcome.schema_valid for outcome in outcomes) == 3,
                 "selection did not choose the most confident schema-valid branch")
        choices, billed = coordinator.expand_and_format_openai_choices(plan, outcomes)
        _require(len(choices) == 4 and billed == 8, "stochastic fork failed to emit or bill the four branches")

        greedy = coordinator.plan_fork(
            "greedy", len(_PROMPT_IDS), n=4, temperature=0.0, base_seed=self.seed,
            free_slots=1, free_kv_pages=2, max_completion_tokens=2,
        )
        greedy_choices, greedy_billed = coordinator.expand_and_format_openai_choices(
            greedy, (replace(winner, choice_index=0),),
        )
        _require(greedy.greedy_deduplicated and greedy.tpu_branches_to_run == 1
                 and [choice["index"] for choice in greedy_choices] == list(range(4))
                 and all(choice["message"]["content"] == winner.content for choice in greedy_choices)
                 and greedy_billed == winner.completion_tokens,
                 "greedy expansion did not reuse one physical completion and bill it once")

        self.winner, self.winner_tokens = winner, emitted_by_branch[winner.choice_index]
        return {
            "sampled_branches": plan.tpu_branches_to_run, "sampling_filtered_candidates": filtered,
            "verified_accept_branches": accepts, "verified_reject_branches": rejects,
            "schema_valid_branches": sum(outcome.schema_valid for outcome in outcomes),
            "winner_choice_index": winner.choice_index, "most_confident_raw_choice_index": raw_best.choice_index,
            "winning_completion_tokens": winner.completion_tokens, "greedy_physical_branches": greedy.tpu_branches_to_run,
            "greedy_logical_choices": len(greedy_choices),
        }

    def stateful_responses_and_offline_idle_spooling(self) -> dict[str, Any]:
        bridge = StatefulResponsesBridgeV3(clock=self.clock)
        model, instructions = "fixture-model", "Look up the requested source."
        turn = bridge.resolve_request({
            "model": model, "input": "Find the source.", "instructions": instructions,
            "tools": [{"type": "function", "name": "lookup", "strict": True, "parameters": _LOOKUP_SCHEMA}],
        })
        committed = _PROMPT_IDS + self.winner_tokens
        parent = bridge.build_and_store_response(
            response_id="resp_lookup", model=model, resolved=turn, content="", finish_reason="tool_calls",
            tool_calls=({"id": "call_lookup", "type": "function", "function": {
                "name": "lookup", "arguments": self.winner.content,
            }},),
            prompt_tokens=len(_PROMPT_IDS), completion_tokens=self.winner.completion_tokens,
            committed_token_ids=committed,
        )
        calls = [item for item in parent["output"] if item["type"] == "function_call"]
        _require(len(calls) == 1 and calls[0]["arguments"] == self.winner.content,
                 "Responses envelope lost the selected function arguments")
        call = calls[0]
        link = {
            "model": model, "previous_response_id": parent["id"], "instructions": instructions,
            "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": "source found"}],
        }
        resumed = bridge.resolve_request(link)
        revised = bridge.resolve_request({**link, "instructions": "Recheck the source before reporting."})
        _require(resumed.prior_token_ids == committed
                 and resumed.messages[-1] == {"role": "tool", "tool_call_id": call["call_id"], "content": "source found"}
                 and revised.prior_token_ids is None and revised.messages[1:] == resumed.messages[1:],
                 "Responses turn reuse was not tied to compatible instructions and the tool output")
        child = bridge.build_and_store_response(
            response_id="resp_lookup_result", model=model, resolved=resumed, content="Found.",
            prompt_tokens=len(committed) + 1, cached_tokens=len(committed), completion_tokens=1,
            committed_token_ids=committed + (17,),
        )
        _require(child["previous_response_id"] == parent["id"]
                 and child["usage"]["input_tokens_details"]["cached_tokens"] == len(committed),
                 "follow-up response was not attributed to its cached parent")

        rows = {}
        for name, current in (("matching", resumed), ("revised", revised)):
            for suffix in ("first", "second"):
                custom_id = f"{name}-{suffix}"
                body = {"model": model, "tools": current.tools, "messages": current.messages + [
                    {"role": "user", "content": f"Replay check {suffix}"},
                ]}
                rows[custom_id] = {
                    "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body,
                }
        keys = {custom_id: compute_batch_prefix_group_key(row["body"]) for custom_id, row in rows.items()}
        expected_groups = set(keys.values())
        _require(len(expected_groups) == 2, "instruction revisions did not split offline prefix groups")
        job_id = "lookup-replay"
        spool_path = self.root / "spool"
        spool = OfflineBatchIdleSpoolerV3(spool_dir=spool_path, clock=self.clock)
        try:
            job = spool.submit_jsonl_batch(
                "".join(json.dumps(row) + "\n" for row in rows.values()), batch_id=job_id,
            )
            blocked = not _lease(spool, active=1)
            in_grace = not _lease(spool, quiet=0.49)
            _require(job.total_requests == 4 and blocked and in_grace and spool.stats()["queued_items"] == 4,
                     "active traffic or the quiet grace period did not protect interactive work")
            self.now += 0.5
            leases = _lease(spool, slots=2)
            _require(len(leases) == 2 and all(job == job_id for job, _ in leases)
                     and len({item.prefix_group_key for _, item in leases}) == 1
                     and all(item.prefix_group_key == keys[item.custom_id] for _, item in leases),
                     "idle leases were not grouped by the real request prefix")
            done, inflight = (item.custom_id for _, item in leases)
            spool.record_item_result(job_id, done, response_body=child)
            _require(spool.stats()["in_flight_items"] == 1,
                     "the spool did not retain the unfinished lease at shutdown")
        finally:
            # Close the handle without draining or returning the outstanding lease.
            spool.close()

        reopened = OfflineBatchIdleSpoolerV3(spool_dir=spool_path, clock=self.clock)
        try:
            recovered = reopened.stats()
            recorded = [json.loads(line) for line in reopened.export_results_jsonl(job_id).splitlines()]
            _require(recovered["queued_items"] == 3 and recovered["in_flight_items"] == 0
                     and len(recorded) == 1 and recorded[0]["custom_id"] == done
                     and recorded[0]["response"]["body"] == child,
                     "reopen lost a recorded response or failed to return the unfinished lease")
            remaining = _lease(reopened)
            ids = {item.custom_id for _, item in remaining}
            _require(ids == set(rows) - {done} and inflight in ids,
                     "restart did not redeliver exactly the unfinished and queued items")
            for batch, item in remaining:
                status = reopened.record_item_result(batch, item.custom_id, response_body=child)
            results = [json.loads(line) for line in reopened.export_results_jsonl(job_id).splitlines()]
            _require(status.status == "completed" and [row["custom_id"] for row in results] == list(rows)
                     and all(row["response"]["body"] == child for row in results),
                     "offline completion lost a result or changed submission order")
            self.prefix_groups = tuple(sorted({item.prefix_group_key for _, item in (*leases, *remaining)}))
        finally:
            reopened.close()

        return {
            "prior_tokens_reused": len(resumed.prior_token_ids),
            "prior_tokens_after_instruction_change": len(revised.prior_token_ids or ()),
            "interactive_blocked": blocked, "quiet_window_blocked": in_grace, "idle_leases": len(leases),
            "requeued_leases": int(inflight in ids), "durable_results": len(results),
            "prefix_groups": len(self.prefix_groups),
        }

    def nvme_slab_compaction_and_ici_gray_failure(self) -> dict[str, Any]:
        loose_root, restored_root = self.root / "loose", self.root / "restored"
        groups = {group: blake2b(group.encode(), digest_size=32).digest() for group in self.prefix_groups}
        orphan = blake2b(b"unreferenced-page", digest_size=32).digest()
        pages = {}
        with NVMeKVTierV3(loose_root, clock=self.clock, async_workers=1) as disk:
            for digest in (*groups.values(), orphan):
                k = self.rng.integers(-16, 16, size=(1, 1, 1, 4, 2), dtype=np.int8)
                scale = np.ones((1, 1, 1, 4), dtype=ml_dtypes.bfloat16)
                page = KVPage(k=k, v=-k, k_scales=scale, v_scales=scale.copy())
                pages[digest] = page
                disk.put_page(digest, page)
            _require(disk.stats()["pages_on_disk"] == len(groups) + 1, "NVMe did not write the loose KV pages")

        live = [digest.hex() for digest in groups.values()]
        files = {path.stem: path for path in loose_root.rglob("*.kvp")}
        before = {key: files[key].read_bytes() for key in live}
        compactor = NVMeKVStorageCompactorV3(loose_root, clock=self.clock)
        sweep = compactor.sweep_orphans(live)
        _require(sweep.orphan_kvp_removed == 1 and not files[orphan.hex()].exists()
                 and all(files[key].exists() for key in live),
                 "orphan sweep removed a live page or left an unreferenced page")
        slab, refs = compactor.compact_kvp_files_into_slab(tuple((key, files[key]) for key in live))
        _require(slab.slab_path is not None and slab.slab_path.suffix == ".kvpack"
                 and slab.packed_pages == slab.source_files_removed == len(live)
                 and all(not files[key].exists() for key in live),
                 "compactor did not durably replace the loose pages with a slab")
        for key in live:
            payload = compactor.read_slab_entry(refs[key])
            _require(payload == before[key], "slab entry differed from the original KVP wire bytes")
            path = restored_root / files[key].relative_to(loose_root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        recovered_groups = []
        with NVMeKVTierV3(restored_root, clock=self.clock, async_workers=1) as restored:
            for group, digest in groups.items():
                saved = restored.get_page(digest)
                _require(saved is not None and _page_matches(saved[0], pages[digest]),
                         "the NVMe reader could not recover bit-exact KV arrays from the slab entry")
                recovered_groups.append(group)
        self.recovered_groups = tuple(recovered_groups)

        monitor = ICIStragglerAndJitterMonitorV3(sustain_windows_for_cordon=3)
        for batch, page, mode, step, count in (
            (4, 128, "plain", 10.0, 63), (8, 256, "dspark", 37.0, 12), (4, 256, "prefill", 95.0, 12),
        ):
            for _ in range(count):
                monitor.observe_step(ShapeStepSample(batch, page, mode, step, (step,) * 4))
        _require(monitor.evaluate().status == "healthy", "healthy shape baselines were mixed")
        monitor.observe_step(ShapeStepSample(4, 128, "plain", 100, (10, 10, 100, 10)))
        spike = monitor.evaluate()
        _require(spike.status == "transient_jitter" and spike.recommended_action == "none"
                 and all(monitor.evaluate() == spike for _ in range(3)),
                 "one spike or rereading the same window caused mitigation")
        for window in range(1, 4):
            for _ in range(8):
                monitor.observe_step(ShapeStepSample(4, 128, "plain", 17, (10, 10, 17, 10)))
            verdict = monitor.evaluate()
            expected = "cordon_gray_failure" if window == 3 else "none"
            _require(verdict.consecutive_anomalous_windows == window and verdict.suspected_straggler_chip == 2
                     and verdict.recommended_action == expected,
                     f"ICI monitor did not require fresh evidence for window {window}: {verdict}")
        shape_count = len(monitor.stats()["buckets"])
        _require(shape_count == 3, "the monitor did not retain independent shape histories")

        return {
            "packed_pages": slab.packed_pages, "slab_payload_bytes": slab.packed_bytes,
            "recovered_bit_exact_pages": len(self.recovered_groups),
            "orphaned_files_removed": sweep.orphan_kvp_removed, "ici_shape_count": shape_count,
            "isolated_spike_status": spike.status, "gray_failure_action": verdict.recommended_action,
            "straggler_chip": verdict.suspected_straggler_chip,
        }

    def capacity_replay_and_cost_ranking(self) -> dict[str, Any]:
        trace = [
            SimulatedRequestSpec(
                float(turn * 3_000), f"tenant-{tenant}", f"{group}:{tenant}",
                3072, 3072, 96 + (self.seed + tenant) % 7,
            )
            for turn in range(3) for group in self.recovered_groups for tenant in range(6)
        ]
        spot = FleetTopologyConfigV3("anchor-plus-spot", hbm_kv_pages_per_replica=2400)
        anchors = replace(spot, name="four-anchors", anchor_replicas=4, spot_replicas=0)
        one = FleetTopologyConfigV3("one-anchor", spot_replicas=0, max_batch_size=2, draft_depth=0)
        simulator = DiscreteEventFleetSimulatorV3()
        ranked = simulator.rank_configurations((one, anchors, spot), trace, min_slo_attainment=0.95)
        names = tuple(report.config_name for report in ranked)
        best, surplus, tight = ranked
        _require(names == ("anchor-plus-spot", "four-anchors", "one-anchor")
                 and min(best.slo_attainment_ratio, surplus.slo_attainment_ratio) >= 0.95
                 and tight.slo_attainment_ratio < 0.95
                 and best.cost_per_million_goodput_tokens_usd < surplus.cost_per_million_goodput_tokens_usd
                 and best.completed_requests == len(trace) and best.prefix_affinity_hit_rate > 0,
                 f"Spot topology did not win the common-trace SLO and cost comparison: {ranked}")
        return {
            "replay_prefix_groups": len(self.recovered_groups), "replay_requests": len(trace),
            "ranked_topologies": names, "winning_slo_attainment": best.slo_attainment_ratio,
            "underprovisioned_slo_attainment": tight.slo_attainment_ratio,
            "winning_prefix_hit_rate": best.prefix_affinity_hit_rate,
            "winning_goodput_tokens_per_sec": best.goodput_tokens_per_sec,
            "winning_ttft_p95_ms": best.ttft_p95_ms,
            "winning_cost_per_million": best.cost_per_million_goodput_tokens_usd,
            "overprovisioned_cost_per_million": surplus.cost_per_million_goodput_tokens_usd,
        }


class Waves16To18RuntimeHarnessV3:
    def __init__(self, *, seed: int = 23):
        self.seed = seed

    def run_all_phases(self) -> Waves16To18VerificationReportV3:
        started = time.perf_counter()
        phases = []
        failed = None
        with TemporaryDirectory(prefix="waves-16-18-") as directory:
            scenario = _Run(seed=self.seed, root=Path(directory))
            for check in (
                scenario.sampling_fork_and_logprobs_selection,
                scenario.stateful_responses_and_offline_idle_spooling,
                scenario.nvme_slab_compaction_and_ici_gray_failure,
                scenario.capacity_replay_and_cost_ranking,
            ):
                name = check.__name__
                if failed is not None:
                    phases.append(Wave18PhaseResult(name, False, {}, f"Not run: {failed} failed"))
                    continue
                try:
                    metrics = check()
                except Exception as exc:
                    failed = name
                    phases.append(Wave18PhaseResult(name, False, {}, f"{type(exc).__name__}: {exc}"))
                else:
                    phases.append(Wave18PhaseResult(name, True, metrics))
        summary = {key: value for phase in phases for key, value in phase.metrics.items()}
        summary["phases_passed"] = sum(phase.passed for phase in phases)
        return Waves16To18VerificationReportV3(
            failed is None, tuple(phases), (time.perf_counter() - started) * 1000, summary,
        )


def format_waves_16_18_markdown(report: Waves16To18VerificationReportV3) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Waves 16–18 runtime verification", "",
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
