# cython: annotation_typing=False
"""CPU verification of request telemetry, deadlines and conversation compaction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isclose
from operator import index
import re
from time import perf_counter
from typing import Any

from .anthropic_document_citations_bridge import AnthropicDocumentAndCitationsBridgeV3
from .canary_rollout_step_controller import ClosedLoopCanaryRolloutControllerV3
from .conversation_compaction_advisor import CompactionAdvisoryV3, ConversationCompactionAdvisorV3
from .logit_bias_and_token_mask_compiler import LogitBiasCompilerV3
from .request_deadline_and_timeout_budget import (
    DeadlineBudgetPropagatorV3,
    PrefillDeadlineVerdictV3,
    RequestDeadlineBudgetV3,
)
from .w3c_traceparent_and_genai_spans import (
    CompletedGenAISpanV3,
    GenAITracePropagatorAndRecorderV3,
    W3CTraceContextV3,
)
from .waves_26_e2e_harness import Waves26RuntimeHarnessV3


@dataclass(frozen=True)
class Wave27PhaseResult:
    phase: str
    passed: bool
    duration_ms: float
    metrics: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class Waves27VerificationReportV3:
    passed: bool
    seed: int
    total_duration_ms: float
    phases: tuple[Wave27PhaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-native evidence, with no nonfinite values."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _verify_trace(seed: int) -> dict[str, Any]:
    recorder = GenAITracePropagatorAndRecorderV3()
    trace_id = f"{seed % ((1 << 128) - 1) + 1:032x}"
    parent_id = "00fedcba98765432"
    parent = f"00-{trace_id}-{parent_id}-03"
    sensitive_state = f"fixture-state-{seed}@example.invalid"
    auth = "fixture-auth-header"
    query, fragment = "fixture-query-user", "fixture-fragment-user"
    endpoint = "/v1/chat/completions"
    inherited_headers = {
        "Traceparent": parent, "Tracestate": f"  vendor={sensitive_state}, , ",
        "tracestate": " team@vendor=opaque\t", "Authorization": auth,
    }
    state = f"vendor={sensitive_state},team@vendor=opaque"
    ctx: W3CTraceContextV3
    ctx, handle = recorder.start_span(inherited_headers, endpoint=f"{endpoint}?user={query}#{fragment}")
    _require(ctx.inbound_valid and ctx.version == "00" and ctx.trace_id == trace_id
             and ctx.parent_span_id == parent_id and ctx.span_id == handle != parent_id
             and ctx.sampled and ctx.trace_flags == 3 and ctx.tracestate == state,
             "valid inherited trace did not retain its parent, flags or sanitized state")
    _require(re.fullmatch(r"[0-9a-f]{16}", handle) is not None and int(handle, 16) != 0,
             "span handle is not a nonzero W3C span ID")
    _require(recorder.format_propagation_headers(ctx) == {
        "traceparent": f"00-{trace_id}-{handle}-03", "x-trace-id": trace_id, "tracestate": state,
    }, "outbound trace headers did not propagate the child context")

    invalid_parents = (
        f"00-{'0' * 32}-{parent_id}-03", f"00-{trace_id}-{'0' * 16}-03",
        f"ff-{trace_id}-{parent_id}-03", parent + "-unexpected",
    )
    for invalid in invalid_parents:
        root = recorder.parse_or_create_context({"traceparent": invalid, "tracestate": state})
        _require(not root.inbound_valid and root.parent_span_id is None and not root.tracestate
                 and re.fullmatch(r"[0-9a-f]{32}", root.trace_id) is not None and int(root.trace_id, 16) != 0
                 and "tracestate" not in recorder.format_propagation_headers(root),
                 "invalid traceparent did not start a clean root")
    invalid_states = ("vendor=first,vendor=second", "vendor=first,broken\r\n=second")
    for invalid in invalid_states:
        clean = recorder.parse_or_create_context({"traceparent": parent[:-2] + "02", "tracestate": invalid})
        outbound = recorder.format_propagation_headers(clean)
        _require(clean.inbound_valid and clean.trace_id == trace_id and not clean.sampled
                 and outbound["traceparent"] == f"00-{trace_id}-{clean.span_id}-02" and "tracestate" not in outbound,
                 "invalid tracestate was retained or changed the valid parent or sampling flags")

    input_tokens = 128 + seed % 32
    completed: CompletedGenAISpanV3 | None = recorder.finish_span(
        handle, input_tokens=input_tokens, cached_input_tokens=64, output_tokens=17,
        ttft_ms=7.5, finish_reason="stop", replica_id="fixture-1",
    )
    expected_attributes = {
        "gen_ai.system": "torad_tpu", "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "inkling-2-small", "gen_ai.usage.input_tokens": input_tokens,
        "gen_ai.usage.cached_input_tokens": 64, "gen_ai.usage.output_tokens": 17,
        "http.route": endpoint, "http.response.status_code": 200,
        "gen_ai.server.time_to_first_token_ms": 7.5, "gen_ai.response.finish_reason": "stop",
        "server.replica_id": "fixture-1",
    }
    _require(completed is not None and completed.trace_id == trace_id and completed.span_id == handle
             and completed.parent_span_id == parent_id and completed.http_status == 200
             and completed.end_epoch_ns >= completed.start_epoch_ns > 0
             and completed.attributes == expected_attributes,
             "completed span lost its context or allowed unexpected telemetry fields")
    batch = recorder.drain_otlp_json_batch(max_spans=1)
    resource, = batch["resourceSpans"]
    scope, = resource["scopeSpans"]
    wire, = scope["spans"]
    _require(resource["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "torad-tpu-serving"}},
    ] and scope["scope"]["name"] == "torad_tpu.gen_ai", "OTLP resource or scope was not identified")
    attrs = {
        key: ({"stringValue": value} if isinstance(value, str)
              else {"intValue": str(value)} if isinstance(value, int) else {"doubleValue": value})
        for key, value in expected_attributes.items()
    }
    _require(wire == {
        "traceId": trace_id, "spanId": handle, "parentSpanId": parent_id, "name": "chat", "kind": 2,
        "startTimeUnixNano": str(completed.start_epoch_ns), "endTimeUnixNano": str(completed.end_epoch_ns),
        "attributes": [{"key": key, "value": value} for key, value in attrs.items()],
    }, "OTLP server-span fields or typed GenAI attributes did not match the completed span")
    serialized = json.dumps(batch, allow_nan=False)
    leaks = sum(marker in serialized for marker in (sensitive_state, auth, query, fragment))
    _require(leaks == 0, "OTLP exported sensitive request metadata")
    drained = recorder.stats()
    _require(drained["spans_drained"] == 1 and drained["active_spans"] == drained["buffered_spans"] == 0
             and recorder.drain_otlp_json_batch() == {"resourceSpans": []},
             "OTLP drain lost or replayed a completed span")
    # Locally generated IDs and measured times are checked, not included in deterministic evidence.
    return {
        "invalid_traceparents_rejected": len(invalid_parents),
        "invalid_tracestates_dropped": len(invalid_states),
        "otlp_server_spans_drained": drained["spans_drained"],
        "sensitive_values_exported": leaks,
    }


def _verify_deadline(seed: int) -> dict[str, Any]:
    now, downstream_now = 20.0, 500.0  # Hosts must not share a monotonic epoch.
    margin = 0.0625
    wire_header = "X-Torad-Remaining-Budget-Ms"
    sender = DeadlineBudgetPropagatorV3(
        default_budget_s=6.0, network_margin_s=margin, safety_factor=0.5, clock=lambda: now,
    )
    receiver = DeadlineBudgetPropagatorV3(network_margin_s=margin, clock=lambda: downstream_now)
    initial_s = 2.5 + seed % 4 / 8
    request = {"x-request-timeout-s": "4.5"}
    sdk = {**request, "X-Stainless-Timeout": "3.75"}
    forwarded = {**sdk, wire_header: str(int(initial_s * 1000))}
    source_cases = (
        (forwarded, "torad_budget_ms", initial_s), (sdk, "stainless_timeout_s", 3.75),
        (request, "request_timeout_s", 4.5), ({}, "default", 6.0),
    )
    budgets: list[RequestDeadlineBudgetV3] = []
    for headers, source, seconds in source_cases:
        budget = sender.extract_budget(headers)
        _require((budget.source, budget.initial_budget_s, budget.started_at_s, budget.deadline_at_s)
                 == (source, seconds, now, now + seconds), f"timeout precedence did not select {source}")
        budgets.append(budget)

    budget = budgets[0]
    initial = int(sender.format_downstream_headers(budget)[wire_header])
    now += 0.25
    outgoing = sender.format_downstream_headers(budget)
    elapsed = int(outgoing[wire_header])
    incoming = receiver.extract_budget(outgoing)
    _require(incoming.started_at_s == downstream_now and isclose(incoming.initial_budget_s, elapsed / 1000),
             "receiving hop did not re-anchor the transmitted remaining budget on its own clock")
    downstream_now += 0.125
    hop = int(receiver.format_downstream_headers(incoming)[wire_header])
    # The fixture has a 62.5 ms margin, so rounding down reserves 63 ms each hop.
    _require(initial == int(initial_s * 1000) - 63 and elapsed == initial - 250
             and hop == elapsed - 125 - 63, "downstream hops failed to subtract elapsed time and travel margin")

    tight = sender.extract_budget({"x-stainless-timeout": "0.375"})
    boundary: PrefillDeadlineVerdictV3 = sender.evaluate_prefill_viability(
        tight, uncached_tokens=400, queued_prefill_tokens_ahead=100, prefill_tokens_per_s=800,
    )
    rejected: PrefillDeadlineVerdictV3 = sender.evaluate_prefill_viability(
        tight, uncached_tokens=400, queued_prefill_tokens_ahead=101, prefill_tokens_per_s=800,
    )
    _require(boundary.viable and boundary.recommended_http_status is None
             and boundary.estimated_min_ttft_s == boundary.remaining_s == 0.3125,
             "exactly affordable optimistic prefill was not admitted")
    _require(not rejected.viable and rejected.reason == "insufficient_budget_for_prefill"
             and rejected.recommended_http_status == 504 and rejected.remaining_s == 0.3125
             and isclose(rejected.estimated_min_ttft_s, 0.313125),
             "prefill that exceeded the optimistic budget did not produce 504")
    downstream_now = incoming.deadline_at_s
    exhausted = receiver.evaluate_prefill_viability(incoming, uncached_tokens=0)
    expired = int(receiver.format_downstream_headers(incoming)[wire_header])
    _require(expired == 0 and not exhausted.viable and exhausted.recommended_http_status == 504
             and exhausted.reason == "deadline_already_expired", "expired deadline regained time on propagation")
    return {
        "budget_source_precedence": tuple(item.source for item in budgets),
        "downstream_budgets_ms": (initial, elapsed, hop, expired),
        "optimistic_boundary_accepted": boundary.viable, "prefill_rejection_status": rejected.recommended_http_status,
    }


def _verify_compaction(seed: int) -> dict[str, Any]:
    advisor = ConversationCompactionAdvisorV3(
        advertised_context=1000, hard_max_context=1200, default_keep_tail_ratio=0.3,
    )
    oa = (f"openai-{seed}-a", f"openai-{seed}-b")
    anth = f"anthropic-{seed}"
    messages = (
        {"role": "system", "content": "Retain the system instruction."},
        {"role": "developer", "content": "Retain the developer instruction."},
        {"role": "user", "content": "Start a lookup."},
        {"role": "assistant", "content": "Looking it up."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call, "type": "function", "function": {"name": "lookup", "arguments": "{}"}} for call in oa
        ]},
        {"role": "tool", "tool_call_id": oa[0], "content": "first result"},
        {"role": "assistant", "content": "Awaiting the other result."},
        {"role": "tool", "tool_call_id": oa[1], "content": "second result"},
        {"role": "user", "content": "Check the source too."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": anth, "name": "lookup", "input": {}}]},
        {"role": "user", "content": "Please use the latest source."},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": anth, "content": "source result"}]},
        {"role": "assistant", "content": "Verified."},
        {"role": "user", "content": "What changed?"},
        {"role": "assistant", "content": "The record was updated."},
    )
    groups = {"openai": (4, 5, 7), "anthropic": (9, 11)}
    sweep = []
    for step in range(14):
        cut, leading, tail = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=step / 13)
        _require(cut is not None and leading == 2 and leading < cut < len(messages) and tail == len(messages) - cut,
                 "cut failed to preserve both instructions and a nonempty tail")
        sweep.append(cut)
    split_groups = 0
    for protocol, positions in groups.items():
        within = [cut for cut in sweep if min(positions) < cut <= max(positions)]
        split_groups += len(within)
        _require(not within and min(sweep) <= min(positions) and max(sweep) > max(positions),
                 f"{protocol} tool group was split or was never tested on both sides of a cut")
    # The ideal boundaries (6.0625 and 10.125) land inside actual tool groups.
    safe_cuts = tuple(advisor.find_atomic_cutpoint(messages, keep_tail_ratio=ratio)[0] for ratio in (0.6875, 0.375))
    _require(safe_cuts == (8, 9), f"advisor did not move both split targets to the nearest safe boundary: {safe_cuts}")

    cases = ((799, "none", 151), (800, "soft_compact_soon", 150),
             (920, "hard_compact_now", 30), (1200, "over_limit", 0))
    advisories: list[CompactionAdvisoryV3] = []
    for tokens, urgency, headroom in cases:
        advice = advisor.evaluate(messages, prompt_tokens=tokens, reserved_output_tokens=50)
        headers = advisor.format_advisory_headers(advice)
        recommended = urgency != "none"
        _require(advice.urgency == headers["X-Torad-Compaction-Urgency"] == urgency
                 and advice.compaction_recommended is recommended and advice.remaining_headroom_tokens == headroom
                 and advice.preserved_leading_system_count == 2
                 and advice.safe_cut_message_index == (12 if recommended else None)
                 and advice.preserved_tail_message_count == (3 if recommended else 13),
                 f"compaction advisory did not match the {urgency} tier or its safe tail")
        advisories.append(advice)
    _require(advisor.find_atomic_cutpoint((*messages[:2], messages[9], messages[11])) == (None, 2, 2),
             "advisor invented a cut in a transcript with no removable complete turns")
    return {
        "urgency_tiers": tuple(advice.urgency for advice in advisories), "protocols_checked": tuple(groups),
        "preserved_leading_instructions": advisories[-1].preserved_leading_system_count,
        "safe_cuts_near_tool_groups": safe_cuts, "split_tool_groups": split_groups,
    }


def _verify_regressions(seed: int) -> dict[str, Any]:
    previous = Waves26RuntimeHarnessV3.run_all_phases(seed=seed)
    failures = [f"{phase.phase}: {phase.error}" for phase in previous.phases if not phase.passed]
    _require(previous.passed and previous.seed == seed and len(previous.phases) == 4 and not failures,
             "Wave 26 regression: " + ("; ".join(failures) or "wrong seed, phase count or verdict"))
    continuity, = (phase for phase in previous.phases if phase.phase == "wave_25_regression_continuity")
    evidence = {"wave26_seed": previous.seed, "wave26_phases_passed": sum(phase.passed for phase in previous.phases)}
    for wave in (25, 24):
        seed_key, count_key = f"wave{wave}_seed", f"wave{wave}_phases_passed"
        _require(continuity.metrics.get(seed_key) == seed and continuity.metrics.get(count_key) == 4,
                 f"Wave 26 did not confirm four passing Wave {wave} phases at the same seed")
        evidence.update({seed_key: continuity.metrics[seed_key], count_key: continuity.metrics[count_key]})

    # Also verify logit_bias, Anthropic document citations, and canary rollout step controller.
    bias_compiler = LogitBiasCompilerV3(vocab_size=256)
    mask = bias_compiler.compile({str((seed % 120) + 8): 12.5, "7": -100.0})
    _require(mask is not None and 7 in mask.hard_banned_ids,
             "logit_bias compiler failed to ban -100 token")
    doc_bridge = AnthropicDocumentAndCitationsBridgeV3()
    _, docs, _ = doc_bridge.preprocess_messages([
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "title": "Spec",
                    "citations": {"enabled": True},
                    "source": {"type": "text", "media_type": "text/plain", "data": "Alpha fact. Beta fact."},
                },
                {"type": "text", "text": "Quote the first sentence."},
            ],
        }
    ])
    cited_blocks = doc_bridge.parse_assistant_citations(
        'Answer <cite doc="0">Alpha fact.</cite>', docs,
    )
    _require(any(b.get("citations") for b in cited_blocks), "document citations extraction failed")
    canary_t = [0.0]
    rollout = ClosedLoopCanaryRolloutControllerV3(clock=lambda: canary_t[0])
    canary_t[0] = 61.0
    adv = rollout.evaluate_tick(samples_in_stage=32, error_rate=0.0, ttft_p99_ratio=1.0)
    _require(adv.action == "advance" and adv.current_stage == "canary_5pct",
             "canary rollout controller failed stage advance")
    evidence["wave27_extra_bridges_verified"] = 3
    return evidence


class Waves27RuntimeHarnessV3:
    """Run deterministic CPU scenarios and retain a separate verdict for each phase."""

    @staticmethod
    def run_all_phases(*, seed: int = 20261201) -> Waves27VerificationReportV3:
        seed = index(seed)
        started = perf_counter()
        phases = []
        for name, verify in (
            ("w3c_traceparent_and_otlp_genai_spans", _verify_trace),
            ("deadline_budget_prefill_viability_and_propagation", _verify_deadline),
            ("tool_safe_conversation_compaction_advisory", _verify_compaction),
            ("wave_26_regression_continuity", _verify_regressions),
        ):
            phase_started = perf_counter()
            try:
                metrics = verify(seed)
            except Exception as exc:
                phases.append(Wave27PhaseResult(
                    name, False, (perf_counter() - phase_started) * 1000, {}, f"{type(exc).__name__}: {exc}",
                ))
            else:
                phases.append(Wave27PhaseResult(name, True, (perf_counter() - phase_started) * 1000, metrics))
        return Waves27VerificationReportV3(
            all(phase.passed for phase in phases), seed, (perf_counter() - started) * 1000, tuple(phases),
        )


def format_wave_27_markdown(report: Waves27VerificationReportV3) -> str:
    """Render CPU timings and evidence as a Markdown table."""
    def cell(text: str) -> str:
        return " ".join(text.splitlines()).replace("\\", "\\\\").replace("|", r"\|")

    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Wave 27 CPU verification", "",
        f"**{status}** · seed {report.seed} · {report.total_duration_ms:.2f} ms", "",
        "| Phase | Result | Duration (ms) | Evidence |", "| --- | --- | ---: | --- |",
    ]
    for phase in report.phases:
        evidence = phase.error or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {cell(phase.phase)} | {verdict} | {phase.duration_ms:.2f} | {cell(evidence)} |")
    return "\n".join(lines) + "\n"
