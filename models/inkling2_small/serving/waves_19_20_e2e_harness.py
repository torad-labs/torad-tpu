# cython: annotation_typing=False
"""CPU-only verification of the Waves 19–20 serving workflows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
from operator import index
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from models.inkling2_small.serving.adaptive_compile_warmup_prioritizer import (
    TrafficDrivenWarmupPrioritizerV3,
)
from models.inkling2_small.serving.anthropic_prompt_cache_breakpoints import (
    AnthropicCacheBreakpointPlannerV3,
)
from models.inkling2_small.serving.fleet_kv_aware_router_bridge import (
    KVAwareSpilloverCoordinatorV3,
)
from models.inkling2_small.serving.multi_replica_kv_directory import (
    FleetKVPageDirectoryV3,
    ReplicaKVDigestV3,
)
from models.inkling2_small.serving.multi_source_draft_arbitrator import (
    MultiSourceDraftArbitratorV3,
    SlotDraftCandidate,
)
from models.inkling2_small.serving.openai_responses_stateful_bridge import StatefulResponsesBridgeV3
from models.inkling2_small.serving.prefix_fleet_router import (
    BoundedLoadConsistentHashRingV3,
    ReplicaHealthSnapshot,
    extract_routing_prefix_key,
)
from models.inkling2_small.serving.sse_responses_event_streamer import (
    ResponsesSSEFrame,
    ResponsesStreamAssemblerV3,
)
from models.inkling2_small.serving.tool_call_schema_healer import DeterministicToolCallHealerV3
from models.inkling2_small.serving.warmup_planner import (
    DecodeShape,
    PrefillShape,
    build_tiered_warmup_plan,
)


@dataclass(frozen=True)
class Wave20PhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class Waves19To20VerificationReportV3:
    passed: bool
    phases: tuple[Wave20PhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


def _require(condition: bool, detail: str) -> None:
    # The harness must check its invariants even in optimized builds.
    if not condition:
        raise AssertionError(detail)


def _read_events(frames: Sequence[ResponsesSSEFrame]) -> list[dict[str, Any]]:
    events = []
    for sequence_number, frame in enumerate(frames):
        fields = frame.encode_sse().decode("utf-8").split("\n")
        _require(
            len(fields) == 4 and fields[2:] == ["", ""]
            and fields[0].startswith("event: ") and fields[1].startswith("data: "),
            "SSE wire framing did not delimit one event",
        )
        event = json.loads(fields[1][6:])
        _require(event["type"] == fields[0][7:] == frame.event, "SSE event names disagreed")
        _require(
            event["sequence_number"] == frame.sequence_number == sequence_number,
            "SSE sequence numbers were not strictly increasing from zero",
        )
        events.append(event)
    _require(events[0]["type"] == "response.created", "SSE stream did not open with response.created")
    _require(events[-1]["type"] == "response.completed", "SSE stream did not complete")
    return events


def _streaming_responses_and_tool_call_healing(seed: int) -> dict[str, Any]:
    model = "verification-model"
    tool = {
        "type": "function", "name": "inspect_patch", "strict": False,
        "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}},
            "required": ["code"], "additionalProperties": False,
        },
    }
    bridge = StatefulResponsesBridgeV3(clock=lambda: 100.0)
    turn1 = bridge.resolve_request({
        "model": model, "instructions": "Inspect the supplied code.",
        "input": "Review this patch.", "tools": [tool], "store": True,
    })
    first = ResponsesStreamAssemblerV3(
        response_id=f"resp_verify_{seed}_1", model=model, resolved=turn1, bridge=bridge, created_at=100,
    )
    fragments = ('{"code":"alpha', '\nbeta",}')
    committed = (101, 102, 103, 104)
    frames = list(first.open_stream())
    frames.extend(first.push_reasoning_delta("Inspect "))
    frames.extend(first.push_reasoning_delta("the draft."))
    frames.extend(first.push_function_call_delta(
        call_index=0, call_id="call_verify_1", name="inspect_patch", arguments_delta=fragments[0],
    ))
    frames.extend(first.push_function_call_delta(call_index=0, arguments_delta=fragments[1]))
    frames.extend(first.finalize(
        finish_reason="tool_calls", prompt_tokens=24, completion_tokens=8,
        reasoning_tokens=2, committed_token_ids=committed,
    ))
    events = _read_events(frames)
    response = events[-1]["response"]
    reasoning, emitted = response["output"]
    reasoning_text = "".join(
        event["delta"] for event in events if event["type"] == "response.reasoning_summary_text.delta"
    )
    _require(
        reasoning["type"] == "reasoning" and reasoning_text == "Inspect the draft."
        and reasoning["summary"][0]["text"] == reasoning_text,
        "reasoning deltas did not round-trip to the final response",
    )
    delta_args = "".join(
        event["delta"] for event in events if event["type"] == "response.function_call_arguments.delta"
    )
    done_args = [
        event["arguments"] for event in events if event["type"] == "response.function_call_arguments.done"
    ]
    _require(
        emitted["type"] == "function_call" and delta_args == emitted["arguments"] == "".join(fragments)
        and done_args == [delta_args],
        "function-call argument bytes changed between streaming and completion",
    )

    healer = DeterministicToolCallHealerV3()
    repaired, repaired_audit = healer.validate_and_heal_call(emitted, healer.compile_tools(turn1.tools))
    strict_schema = healer.compile_tools([{**tool, "strict": True}])
    unchanged, strict_audit = healer.validate_and_heal_call(emitted, strict_schema)
    _require(
        repaired_audit.status == "repaired_syntactic" and json.loads(repaired["arguments"]) == {"code": "alpha\nbeta"},
        "non-strict repair did not preserve the original code text",
    )
    _require(
        strict_audit.status == "invalid_json" and strict_audit.strict and unchanged == emitted
        and emitted["arguments"] == delta_args,
        "strict validation mutated or accepted malformed arguments",
    )
    _, validated_audit = healer.validate_and_heal_call(repaired, strict_schema)
    _require(validated_audit.status == "valid", "repaired call did not pass strict revalidation")

    turn2 = bridge.resolve_request({
        "model": model, "previous_response_id": response["id"],
        "input": [{"type": "function_call_output", "call_id": repaired["call_id"], "output": {"checked": True}}],
    })
    _require(
        turn2.prior_token_ids == committed and turn2.tools == turn1.tools
        and turn2.messages[-1]["role"] == "tool" and turn2.messages[-1]["tool_call_id"] == repaired["call_id"]
        and json.loads(turn2.messages[-1]["content"]) == {"checked": True},
        "continuation did not recover committed context and the matching tool result",
    )
    second = ResponsesStreamAssemblerV3(
        response_id=f"resp_verify_{seed}_2", model=model, resolved=turn2, bridge=bridge, created_at=101,
    )
    resumed_events = _read_events((
        *second.open_stream(), *second.push_text_delta("Patch "),
        *second.push_text_delta("validated."), *second.finalize(
            prompt_tokens=32, cached_tokens=len(committed), completion_tokens=3,
        ),
    ))
    final = resumed_events[-1]["response"]
    streamed_text = "".join(
        event["delta"] for event in resumed_events if event["type"] == "response.output_text.delta"
    )
    _require(
        final["previous_response_id"] == response["id"]
        and final["output"][0]["content"][0]["text"] == streamed_text == "Patch validated."
        and final["usage"]["input_tokens_details"]["cached_tokens"] == len(committed),
        "resumed response did not retain its link, cache usage, and streamed final text",
    )
    return {
        "turn1_sse_frames": len(events),
        "turn2_sse_frames": len(resumed_events),
        "non_strict_status": repaired_audit.status,
        "strict_status": strict_audit.status,
        "resumed_prefix_tokens": len(turn2.prior_token_ids),
        "final_output": streamed_text,
    }


def _anthropic_cache_breakpoints_and_ttl_accounting() -> dict[str, Any]:
    planner = AnthropicCacheBreakpointPlannerV3()

    def marker(ttl: str) -> dict[str, str]:
        return {"type": "ephemeral", "ttl": ttl}

    tool = {
        "name": "inspect", "description": "read code", "input_schema": {"type": "object"},
        "cache_control": marker("1h"),
    }
    system = {"type": "text", "text": "Read all inputs", "cache_control": marker("1h")}
    first_message = {
        "role": "user",
        "content": [{"type": "text", "text": "Keep this context", "cache_control": marker("5m")}],
    }

    def request(answer: str, tail: str) -> dict[str, Any]:
        return {
            "tools": [tool], "system": [system], "messages": [
                first_message,
                {"role": "assistant", "content": [{"type": "text", "text": answer, "cache_control": marker("5m")}]},
                {"role": "user", "content": tail},
            ],
        }

    def encode_fixture_prefix(messages: Sequence[dict[str, Any]], include_tools: bool) -> int:
        # Toy word tokenizer: derives offsets from actual extracted prefixes.
        tool_words = len((tool["name"] + " " + tool["description"]).split()) if include_tools else 0
        return tool_words + sum(len(message["content"].split()) for message in messages)

    cold_specs = planner.extract_breakpoints(request("Record old evidence", "More details"))
    resumed_specs = planner.extract_breakpoints(request("Record the new result", "What changed today"))
    _require(
        tuple((spec.scope, spec.ttl_label) for spec in cold_specs)
        == (("tools", "1h"), ("system", "1h"), ("messages", "5m"), ("messages", "5m")),
        "request did not yield the four ordered TTL markers",
    )
    _require(cold_specs[:3] == resumed_specs[:3] and cold_specs[3] != resumed_specs[3],
             "continuation did not share exactly the first three breakpoint prefixes")

    cold_total, resumed_total = 14, 16
    cold_plan = planner.resolve_token_offsets(
        cold_specs, encode_prefix_len_fn=encode_fixture_prefix, total_prompt_tokens=cold_total,
    )
    resumed_plan = planner.resolve_token_offsets(
        resumed_specs, encode_prefix_len_fn=encode_fixture_prefix, total_prompt_tokens=resumed_total,
    )
    cold_offsets = tuple(point[0] for point in cold_plan.breakpoints)
    resumed_offsets = tuple(point[0] for point in resumed_plan.breakpoints)
    _require(cold_offsets == (3, 6, 9, 12) and resumed_offsets == (3, 6, 9, 13),
             "resolved token boundaries disagreed with the rendered fixture")
    _require(cold_plan.effective_session_ttl_seconds == resumed_plan.effective_session_ttl_seconds == 3600,
             "session TTL did not retain the 1h prefix")

    cached = cold_offsets[2]
    cold = planner.attribute_usage(
        total_prompt_tokens=cold_total, matched_cached_tokens=0, token_plan=cold_plan,
    ).to_anthropic_usage_dict(output_tokens=0)
    resumed = planner.attribute_usage(
        total_prompt_tokens=resumed_total, matched_cached_tokens=cached, token_plan=resumed_plan,
    ).to_anthropic_usage_dict(output_tokens=0)
    for usage, total, expected in (
        (cold, cold_total, (6, 6, 0, 2)),
        (resumed, resumed_total, (0, 4, 9, 3)),
    ):
        long_write = usage["cache_creation"]["ephemeral_1h_input_tokens"]
        short_write = usage["cache_creation"]["ephemeral_5m_input_tokens"]
        read = usage["cache_read_input_tokens"]
        uncached = usage["input_tokens"]
        _require(
            (long_write, short_write, read, uncached) == expected
            and usage["cache_creation_input_tokens"] == long_write + short_write
            and long_write + short_write + read + uncached == total,
            "cache read, write by TTL, and uncached counts did not partition the prompt",
        )
    return {
        "resolved_offsets": cold_offsets,
        "resumed_offsets": resumed_offsets,
        "effective_ttl_seconds": cold_plan.effective_session_ttl_seconds,
        "cold_usage": cold,
        "resumed_usage": resumed,
    }


def _bloom_kv_directory_and_spillover_handoff_routing(seed: int) -> dict[str, Any]:
    rng = Random(seed)
    hashes = tuple(rng.randbytes(32) for _ in range(6))
    body = {"messages": [{"role": "user", "content": f"Shared prefix {seed}"}]}
    _, prefix_key = extract_routing_prefix_key(body)
    ring = BoundedLoadConsistentHashRingV3(vnodes_per_replica=8, clock=lambda: 100.0)
    replicas = {name: ReplicaHealthSnapshot(name, f"http://{name}.invalid") for name in ("a", "b", "c")}
    for snapshot in replicas.values():
        ring.upsert_replica(snapshot)
    primary = ring.route_request(body).replica_id
    peer = next(name for name in replicas if name != primary)
    directory = FleetKVPageDirectoryV3(clock=lambda: 100.0)
    router = KVAwareSpilloverCoordinatorV3(ring, directory)

    def advertise(replica: str, epoch: int, warm: bool) -> None:
        digest = ReplicaKVDigestV3.from_page_hashes(
            replica, hashes if warm else (), epoch=epoch, created_at=100.0,
        )
        ingested = directory.ingest_digest(ReplicaKVDigestV3.from_dict(digest.to_dict()))
        _require(ingested, "fresh replica Bloom digest was rejected")

    for replica in replicas:
        advertise(replica, 1, replica == primary)
    plans = [router.plan_route(prefix_key, ordered_page_hashes=hashes)]
    advertise(primary, 2, False)
    advertise(peer, 2, True)
    plans.append(router.plan_route(prefix_key, ordered_page_hashes=hashes))

    # The peer still advertises data and has physical slots, but 18 decodes
    # put it above the ring's bounded-load cap with the other replicas idle.
    ring.upsert_replica(replace(replicas[peer], active_decode_sessions=18, inflight_requests=18))
    plans.append(router.plan_route(prefix_key, ordered_page_hashes=hashes))

    local, redirect, handoff = plans
    strategies = tuple(plan.strategy for plan in plans)
    _require(
        strategies == ("primary_warm", "redirected_to_warm_peer", "cold_target_with_donor_handoff")
        and tuple(plan.target_replica for plan in plans) == (primary, peer, primary),
        "ring and Bloom directory did not produce all three warm routing paths",
    )
    _require(
        all(plan.matched_contiguous_pages == len(hashes) for plan in plans)
        and not local.handoff_headers and not redirect.handoff_headers
        and handoff.donor_replica == peer
        and handoff.handoff_headers == {
            "X-Torad-KV-Donor-Replica": peer, "X-Torad-KV-Donor-Pages": str(len(hashes)),
        },
        "handoff did not carry the overloaded warm donor and matched page count",
    )
    _require(
        0 < handoff.estimated_ttft_saved_ms < redirect.estimated_ttft_saved_ms
        and directory.stats()["active_replicas"] == len(replicas),
        "request did not show positive estimated handoff savings across three live digests",
    )
    return {
        "replicas": directory.stats()["active_replicas"],
        "primary": primary,
        "warm_peer": peer,
        "routing_strategies": strategies,
        "handoff_headers": handoff.handoff_headers,
        "handoff_estimated_ttft_saved_ms": round(handoff.estimated_ttft_saved_ms, 2),
    }


def _traffic_warmup_shield_and_draft_arbitration(seed: int) -> dict[str, Any]:
    priority = TrafficDrivenWarmupPrioritizerV3()
    safety_prefill = PrefillShape(1, 2048, "last")
    safety_decode = DecodeShape(1, "full_vocab")
    hot_prefill = PrefillShape(1, 1024, "last")
    hot_decode = DecodeShape(16, "full_vocab")
    for shape, hit_count, compile_ms in (
        (safety_prefill, 1, 4000), (safety_decode, 1, 4000), (hot_prefill, 80, 9000), (hot_decode, 40, 8000),
    ):
        priority.record_shape_hit(shape, weight=hit_count, now=100)
        priority.mark_compiled(shape, compile_ms=compile_ms)
    restored = TrafficDrivenWarmupPrioritizerV3()
    with TemporaryDirectory(prefix="waves-19-20-") as directory:
        profile = Path(directory) / "warmup.json"
        priority.save_profile(profile, decay_factor=0.5)
        loaded = restored.load_profile(profile)

    traffic = restored.stats()
    _require(
        loaded == 4 and traffic["compiled_count"] == 0
        and tuple(item["hit_count"] for item in traffic["top_hot_shapes"][:2]) == (40, 20),
        "profile reload lost decayed traffic or treated a saved executable as resident",
    )
    base = build_tiered_warmup_plan(
        max_slots=16, max_context=2048, essential_decode_batches=(1, 8)
    )
    warmup = restored.reprioritize_warmup_plan(base, essential_budget_ms=25_000)
    _require(
        hot_prefill in base.secondary.prefill and hot_decode in base.secondary.decode
        and warmup.essential.prefill == (safety_prefill, hot_prefill)
        and warmup.essential.decode == (safety_decode, hot_decode),
        "profile did not promote observed traffic while retaining baseline shapes",
    )

    restored.mark_compiled(hot_prefill)
    restored.mark_compiled(hot_decode)
    requested_decode = DecodeShape(12, "full_vocab")
    prefill = restored.resolve_runtime_shape(PrefillShape(1, 768, "last"), active_interactive_decodes=2)
    decode = restored.resolve_runtime_shape(requested_decode, active_interactive_decodes=2)
    idle = restored.resolve_runtime_shape(requested_decode, active_interactive_decodes=0)
    _require(
        prefill.action == decode.action == "pad_to_compiled"
        and prefill.target_shape == hot_prefill and decode.target_shape == hot_decode
        and prefill.avoided_compile_stall and decode.avoided_compile_stall
        and 1 < prefill.padding_overhead_ratio <= 2 and 1 < decode.padding_overhead_ratio <= 2
        and idle.action == "compile_cold" and idle.target_shape == requested_decode and not idle.avoided_compile_stall,
        "cold-compile shield did not distinguish active and idle decode",
    )

    # Draft only real active slots; padded dummy slots are not candidates.
    rng = Random(seed)
    slots = tuple(range(requested_decode.batch_size))
    sources = ("schema_jump", "tool_grammar", "local_pld", "repo_span")
    drafts = [
        SlotDraftCandidate(slot, source, tuple(rng.randrange(1, 4096) for _ in range(3)), prior_confidence=1.0)
        for slot, source in enumerate(sources)
    ]
    arbitrator = MultiSourceDraftArbitratorV3(ema_alpha=1.0)
    costs = {"plain_step_ms": 10.0, "cpu_verify_step_ms": 12.0, "dspark_hybrid_step_ms": 16.0,
             "dspark_draft_depth": 3}
    cpu = arbitrator.arbitrate_step(slots, drafts, dspark_available=False, **costs)
    _require(cpu.batch_mode == "cpu_token_verify" and cpu.slot_cpu_draft_tokens == {
        candidate.slot_id: candidate.tokens for candidate in drafts
    }, "CPU verification did not carry all four real draft sources")

    arbitrator.record_outcome("dspark_neural", proposed_count=100, accepted_count=90)
    hybrid = arbitrator.arbitrate_step(slots, drafts, **costs)
    plain = arbitrator.arbitrate_step(slots, drafts, itl_headroom_ms=5.0, **costs)
    _require(
        hybrid.batch_mode == "dspark_hybrid" and hybrid.slot_sources[0] == "schema_jump"
        and "dspark_neural" in hybrid.slot_sources.values() and set(hybrid.slot_sources) == set(slots)
        and plain.batch_mode == "plain" and plain.verify_depth == 0
        and plain.reason == "plain_itl_fallback" and not plain.slot_cpu_draft_tokens,
        "draft arbitration did not mix CPU and DSpark or fall back under ITL pressure",
    )
    return {
        "restored_shapes": loaded,
        "promoted_prefill_q_len": hot_prefill.q_len,
        "promoted_decode_batch_size": hot_decode.batch_size,
        "active_prefill_action": prefill.action,
        "active_decode_action": decode.action,
        "idle_decode_action": idle.action,
        "cold_stalls_avoided": restored.stats()["cold_stalls_avoided"],
        "cpu_draft_sources": tuple(cpu.slot_sources[slot] for slot in range(len(sources))),
        "draft_modes": (cpu.batch_mode, hybrid.batch_mode, plain.batch_mode),
        "itl_fallback_reason": plain.reason,
    }


class Waves19To20RuntimeHarnessV3:
    """Run deterministic scenarios without live serving, network, or TPU use."""

    def __init__(self, *, seed: int = 29) -> None:
        self._seed = index(seed)

    def run_all_phases(self) -> Waves19To20VerificationReportV3:
        start = perf_counter()
        scenarios = (
            ("streaming_responses_and_tool_call_healing", _streaming_responses_and_tool_call_healing, (self._seed,)),
            ("anthropic_cache_breakpoints_and_ttl_accounting", _anthropic_cache_breakpoints_and_ttl_accounting, ()),
            ("bloom_kv_directory_and_spillover_handoff_routing", _bloom_kv_directory_and_spillover_handoff_routing, (self._seed,)),
            ("traffic_warmup_shield_and_draft_arbitration", _traffic_warmup_shield_and_draft_arbitration, (self._seed,)),
        )
        phases = []
        for name, run, arguments in scenarios:
            try:
                phases.append(Wave20PhaseResult(name, True, run(*arguments)))
            except Exception as exc:
                phases.append(Wave20PhaseResult(name, False, {}, f"{type(exc).__name__}: {exc}"))
        passed = sum(result.passed for result in phases)
        return Waves19To20VerificationReportV3(
            passed == len(phases), tuple(phases), (perf_counter() - start) * 1000,
            {"seed": self._seed, "phases_total": len(phases), "phases_passed": passed,
             "phases_failed": len(phases) - passed},
        )


def format_waves_19_20_markdown(report: Waves19To20VerificationReportV3) -> str:
    """Render aggregate and phase evidence without implying a live TPU test."""
    lines = [
        "# Waves 19–20 Verification", "",
        f"**{'PASS' if report.passed else 'FAIL'}** — "
        f"{sum(phase.passed for phase in report.phases)}/{len(report.phases)} phases, "
        f"{report.elapsed_ms:.2f} ms (CPU only; no network or TPU).", "",
    ]
    for result in report.phases:
        lines.extend((f"## {'PASS' if result.passed else 'FAIL'}: {result.phase}", ""))
        if result.detail:
            lines.extend((result.detail.replace("\n", " "), ""))
        for key, value in sorted(result.metrics.items()):
            lines.append(f"- {key}: {json.dumps(value, sort_keys=True, ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
