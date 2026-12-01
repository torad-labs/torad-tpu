# cython: annotation_typing=False
"""Run the Wave 24 protocol, scheduling, sizing and offline paths on CPU."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isclose
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from .anthropic_message_batches_bridge import AnthropicMessageBatchesAdapterV3
from .fleet_capacity_cli_runner import WORKLOAD_PRESETS, build_preset_trace, parse_trace_jsonl, run_capacity_study
from .logprobs_calibration_streamer import EmittedTokenLogprobEntry, StreamingLogprobsAssemblerV3
from .offline_batch_idle_filler import OfflineBatchIdleSpoolerV3
from .openai_legacy_completions_fim_bridge import LegacyCompletionsAndFIMBridgeV3, ResolvedCompletionRequestV3
from .qos_aging_admission_queue import (
    PoppedAdmissionDecisionV3,
    QueuedAdmissionTicketV3,
    StarvationFreeQoSAdmissionQueueV3,
)


@dataclass(frozen=True)
class Wave24PhaseResult:
    phase: str
    passed: bool
    duration_ms: float
    metrics: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class Waves24VerificationReportV3:
    all_passed: bool
    seed: int
    total_duration_ms: float
    phases: tuple[Wave24PhaseResult, ...]

    @property
    def passed(self) -> bool:
        return self.all_passed

    def to_dict(self) -> dict[str, Any]:
        """A JSON-native copy, independent of the report's tuples and dicts."""
        payload = _json_native(asdict(self))
        payload["passed"] = self.all_passed
        return payload


def _json_native(value):
    if isinstance(value, dict):
        return {key: _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


def _legacy_completions_and_fim(seed: int) -> dict[str, Any]:
    bridge = LegacyCompletionsAndFIMBridgeV3()
    raw = bridge.resolve_request({"prompt": "\n  original", "max_tokens": 4, "stop": "END"})
    ids = (0, seed % 201_088, 201_087)
    tokenized = bridge.resolve_request({"prompt": list(ids), "echo": True})
    prefix, suffix = "answer = ", "\nprint(answer)"
    infill = bridge.resolve_request({"prompt": prefix, "suffix": suffix})
    _require(isinstance(raw, ResolvedCompletionRequestV3) and raw.mode == "raw_text"
             and raw.rendered_prompt_text == "\n  original" and raw.stop_sequences == ("END",),
             "raw completion prompt was wrapped or changed")
    _require(tokenized.mode == "token_ids" and tokenized.pretokenized_ids == ids
             and tokenized.rendered_prompt_text is None and not tokenized.echo_prefix_text,
             "token IDs were not passed through without inventing decoded echo")
    _require(infill.mode == "fim_infill" and infill.suffix_text == suffix
             and infill.rendered_prompt_text == f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>",
             "FIM did not render the exact prefix, suffix, and middle markers")

    echoed = bridge.resolve_request({"prompt": "café\n", "echo": True, "stream": True, "logprobs": 2})
    echo_entries = tuple(
        EmittedTokenLogprobEntry(piece, token, -9999.0, tuple(piece.encode("utf-8")), (), 0.0, 0.0)
        for token, piece in enumerate(("café", "\n"))
    )
    output_pieces = {2: "α", 3: " 🧪", 4: "x"}
    assembler = StreamingLogprobsAssemblerV3(output_pieces.__getitem__, top_logprobs=echoed.logprobs_top_k)
    generated = (
        assembler.append_step(2, (2, 4), (2.5, 0.0)),
        assembler.append_step(3, (3, 4), (3.0, 0.0)),
    )
    text = "".join(entry.token for entry in generated)
    expected_offsets = (0, 4, 5, 6)
    logprobs = bridge.format_legacy_logprobs(echo_entries + generated)
    params = {"request_id": f"cmpl-fixture-{seed}", "model": "fixture-model", "created": 1_700_000_000}
    reply = bridge.format_completion_response(
        **params, text=text, finish_reason="stop", prompt_tokens=len(echo_entries),
        completion_tokens=len(generated), echo_prefix_text=echoed.echo_prefix_text, logprobs_payload=logprobs,
    )
    choice, = reply["choices"]
    _require(echoed.echo and echoed.stream and choice["text"] == "café\nα 🧪"
             and tuple(choice["logprobs"]["text_offset"]) == expected_offsets
             and "".join(choice["logprobs"]["tokens"]) == choice["text"]
             and choice["logprobs"]["token_logprobs"] == [-9999.0, -9999.0, *(e.logprob for e in generated)]
             and reply["usage"]["completion_tokens"] == len(generated),
             "echo logprobs did not align by Unicode character or echoed tokens were counted twice")

    # This is the in-process caller of the bridge, not the live HTTP route.
    frames = (
        bridge.format_sse_chunk(**params, text_delta=echoed.echo_prefix_text,
                                logprobs_payload=bridge.format_legacy_logprobs(echo_entries)),
        bridge.format_sse_chunk(**params, text_delta=text,
                                logprobs_payload=bridge.format_legacy_logprobs(
                                    generated, initial_text_offset=len(echoed.echo_prefix_text))),
        bridge.format_sse_chunk(**params, text_delta="", finish_reason="stop", usage=reply["usage"]),
        b"data: [DONE]\n\n",
    )
    messages = b"".join(frames).split(b"\n\n")
    _require(messages[-1] == b"" and messages[-2] == b"data: [DONE]"
             and all(frame.startswith(b"data: ") for frame in messages[:-1])
             and messages.count(b"data: [DONE]") == 1, "legacy SSE did not terminate with one framed [DONE]")
    decoded = [json.loads(frame[6:]) for frame in messages[:-2]]
    _require(all(chunk["object"] == "text_completion" for chunk in decoded)
             and "".join(chunk["choices"][0]["text"] for chunk in decoded) == choice["text"]
             and tuple(offset for chunk in decoded[:-1]
                       for offset in chunk["choices"][0]["logprobs"]["text_offset"]) == expected_offsets
             and decoded[-1]["choices"][0]["finish_reason"] == "stop"
             and decoded[-1]["usage"] == reply["usage"],
             "streamed choices, offsets, or terminal usage diverged from non-streaming output")
    return {"resolved_modes": (raw.mode, tokenized.mode, infill.mode), "echo_text_offsets": expected_offsets,
            "stream_data_frames": len(decoded), "stream_done_frames": messages.count(b"data: [DONE]")}


def _admit(queue: StarvationFreeQoSAdmissionQueueV3, *, budget: int | None = None) -> PoppedAdmissionDecisionV3:
    decision = queue.pop_next(max_uncached_tokens_budget=budget)
    _require(isinstance(decision, PoppedAdmissionDecisionV3)
             and isinstance(decision.ticket, QueuedAdmissionTicketV3), "expected an admission decision and ticket")
    if budget is not None:
        _require(decision.ticket.uncached_tokens <= budget, "admission exceeded the supplied hard token budget")
    return decision


def _qos_aging_and_deficit_admission(seed: int) -> dict[str, Any]:
    clock = _Clock()
    queue = StarvationFreeQoSAdmissionQueueV3(clock=clock)
    tiers = ("critical", "interactive", "standard", "background")
    for tier in reversed(tiers):
        queue.enqueue(tier, tier, qos_tier=tier, uncached_tokens=30)
    admitted = tuple(_admit(queue).ticket.qos_tier for _ in tiers)
    _require(admitted == tiers and queue.pop_next() is None, "fresh admissions did not follow QoS tier order")

    fairness = StarvationFreeQoSAdmissionQueueV3(clock=clock, tenant_quantum_tokens=4)
    quiet = fairness.enqueue("quiet", "quiet", uncached_tokens=11)
    noisy_count = 6 + seed % 5
    for i in range(noisy_count):
        fairness.enqueue(f"noisy-{i}", "noisy", uncached_tokens=2)
    scheduled = [_admit(fairness, budget=11) for _ in range(4)]
    order = [admit.ticket.request_id for admit in scheduled]
    _require(order == ["noisy-0", "noisy-1", "quiet", "noisy-2"]
             and len({int(admit.effective_score // 5) for admit in scheduled}) == 1
             and scheduled[2].ticket == quiet and fairness.stats()["queued_total"] == noisy_count - 3,
             "the quiet peer did not accumulate token credit in the same score band")

    scores = []
    for wait in (0.0, 2.0, 4.0):
        clock.now = 100
        aging = StarvationFreeQoSAdmissionQueueV3(clock=clock)
        aging.enqueue("aging", "tenant", qos_tier="standard", uncached_tokens=100)
        clock.now += wait
        aged = _admit(aging)
        _require(not aged.starvation_escalated and aged.wait_ms == 1000 * wait,
                 "quadratic fixture did not measure a pre-escalation admission")
        scores.append(aged.effective_score)
    deltas = tuple(score - scores[0] for score in scores[1:])
    _require(all(isclose(delta, expected, abs_tol=1e-12) for delta, expected in zip(deltas, (1.0, 4.0))),
             "QoS aging did not grow quadratically")

    clock.now = 0
    hard = StarvationFreeQoSAdmissionQueueV3(clock=clock, tenant_quantum_tokens=4)
    old = hard.enqueue("old", "batch", qos_tier="background", uncached_tokens=12_000)
    clock.now = 14.0
    hard.enqueue("early-critical", "human", qos_tier="critical", uncached_tokens=8)
    early = _admit(hard, budget=12_000)
    _require(early.ticket.request_id == "early-critical" and not early.starvation_escalated,
             "background escaped priority before the hard escalation ceiling")
    clock.now = 15
    hard.enqueue("fits", "human", qos_tier="critical", uncached_tokens=8)
    _require(hard.pop_next(max_uncached_tokens_budget=0) is None
             and _admit(hard, budget=8).ticket.request_id == "fits"
             and hard.pop_next(max_uncached_tokens_budget=11_999) is None,
             "escalated work bypassed the hard token budget or blocked a fitting request")
    hard.enqueue("new-critical", "human", qos_tier="critical", uncached_tokens=8)
    escalation = _admit(hard, budget=12_000)
    _require(escalation.ticket == old and escalation.wait_ms == 15_000 and escalation.starvation_escalated
             and hard.stats()["starvation_escalations"] == 1,
             "a fitting background ticket was not escalated at 15 seconds")
    return {"tier_order": admitted, "noisy_burst_size": noisy_count,
            "quiet_admission_position": order.index("quiet") + 1, "quadratic_aging_deltas": deltas,
            "escalated_wait_ms": escalation.wait_ms, "budget_exclusions_checked": 2}


def _check_study(study: dict[str, Any], request_count: int) -> list[dict[str, Any]]:
    ranked = study["ranked_reports"]
    _require(study["trace_request_count"] == request_count and len(ranked) == 4
             and len({row["config_name"] for row in ranked}) == 4 and "# Fleet capacity replay" in study["markdown"],
             "capacity replay did not rank four candidate topologies on the complete trace")
    best = ranked[0]
    _require(study["recommended_config"] == best["config_name"]
             and study["meets_slo_target"] is (best["slo_attainment_ratio"] >= 0.95),
             "capacity recommendation or SLA flag disagreed with the ranked winner")
    return ranked


def _fleet_capacity_topology_study(seed: int) -> dict[str, Any]:
    # Rotate one full preset per seed. A short file-backed trace covers all
    # three workload shapes on every run without replaying all 60s presets
    # three times (the full preset studies alone take about 50 ms on mac-mini).
    selected = WORKLOAD_PRESETS[seed % len(WORKLOAD_PRESETS)]
    full = build_preset_trace(selected, seed=seed)
    study = run_capacity_study(preset=selected, seed=seed, ttft_slo_ms=1e9, itl_slo_ms=1e9)
    ranked = _check_study(study, len(full))
    _require(study["meets_slo_target"] and all(row["completed_requests"] == len(full) for row in ranked)
             and all(row["slo_attainment_ratio"] == 1 for row in ranked)
             and [row["cost_per_million_goodput_tokens_usd"] for row in ranked]
             == sorted(row["cost_per_million_goodput_tokens_usd"] for row in ranked),
             "SLA-qualified configurations were not ranked by cost")

    samples = [row for preset in WORKLOAD_PRESETS for row in build_preset_trace(preset, seed=seed, duration_s=1)[:2]]
    payload = "".join(json.dumps(asdict(row)) + "\n" for row in samples)
    parsed = parse_trace_jsonl(payload)
    _require(parsed == samples and len(parsed) == 2 * len(WORKLOAD_PRESETS),
             "preset rows did not survive the production JSONL parser")
    with TemporaryDirectory(prefix="wave24-capacity-") as directory:
        trace_path = Path(directory) / "fixture.jsonl"
        trace_path.write_text(payload, encoding="utf-8")
        tight = run_capacity_study(preset=None, trace_path=trace_path, ttft_slo_ms=0, itl_slo_ms=0)
    fallback = _check_study(tight, len(parsed))
    _require(not tight["meets_slo_target"] and all(
        row["slo_attainment_ratio"] == 0 and row["cost_per_million_goodput_tokens_usd"] is None for row in fallback
    ), "an impossible SLA was reported as compliant or had a finite cost per goodput token")
    return {"presets_verified": WORKLOAD_PRESETS, "full_preset": selected, "preset_request_count": len(full),
            "ranked_topologies_per_study": len(ranked), "jsonl_roundtrip_rows": len(parsed),
            "recommended_topology": study["recommended_config"], "slo_gate_checked": True}


def _anthropic_message_batches_lifecycle(seed: int) -> dict[str, Any]:
    clock = _Clock()
    spool = OfflineBatchIdleSpoolerV3(clock=clock)
    adapter = AnthropicMessageBatchesAdapterV3(spool, wall_clock=lambda: 1_700_000_000)
    spec = {"model": "fixture-model", "max_tokens": 10, "system": "Use the shared prompt.",
            "stop_sequences": ["</done>"]}

    def submit(batch_id, ids):
        return adapter.submit_message_batch({"requests": [
            {"custom_id": custom_id, "params": {**spec, "messages": [
                {"role": "user", "content": f"Fixture {seed}: {custom_id:<8}"},
            ]}} for custom_id in ids
        ]}, batch_id=batch_id)

    def lease(*, active=0, slots=4):
        return spool.pop_dispatchable_items(active_interactive_count=active, pending_interactive_count=0,
                                            last_interactive_completed_age_s=2, free_slots=slots, free_hbm_ratio=0.9)

    def complete(batch_id, item, *, finish):
        choice = {"message": {"role": "assistant", "content": f"Result {item.custom_id} 🧪"},
                  "finish_reason": finish}
        if finish == "stop":
            choice["stop_sequence"] = item.body["stop"][0]
        return spool.record_item_result(batch_id, item.custom_id, response_body={
            "id": f"msg_{item.custom_id}", "model": item.body["model"], "choices": [choice],
            "usage": {"prompt_tokens": item.estimated_prompt_tokens, "completion_tokens": 2},
        })

    def rows(batch_id):
        payload = adapter.export_message_batch_results_jsonl(batch_id)
        _require(not payload or payload.endswith("\n"), "batch JSONL did not terminate every record with LF")
        return [json.loads(line) for line in payload.split("\n") if line]

    try:
        created = submit("msgbatch_done", ("first", "second"))
        _require(created["processing_status"] == "in_progress" and created["request_counts"]["processing"] == 2
                 and created["results_url"] is None and rows(created["id"]) == [],
                 "new Anthropic batch did not start with no completed results")
        blocked = not lease(active=1)
        _require(blocked and spool.stats()["queued_items"] == 2, "interactive traffic did not block the idle spool")
        clock.now = 2
        jobs = lease()
        _require(len(jobs) == 2 and {job for job, _ in jobs} == {created["id"]}
                 and len({item.prefix_group_key for _, item in jobs}) == 1,
                 "idle spool did not lease exactly the shared-prefix requests")
        # Use the admission queue for the leased work as well; this fixture
        # completes it in reverse order to test submission-order export.
        queue = StarvationFreeQoSAdmissionQueueV3(clock=clock)
        for job, item in reversed(jobs):
            queue.enqueue(item.custom_id, "offline", qos_tier="background",
                          uncached_tokens=item.estimated_prompt_tokens, payload=(job, item))
        clock.now = 3
        for finish in ("length", "stop"):
            job, item = _admit(queue).ticket.payload
            complete(job, item, finish=finish)
        finished = adapter.get_message_batch(created["id"])
        good = rows(created["id"])
        _require(finished["processing_status"] == "ended" and finished["request_counts"]["succeeded"] == 2
                 and finished["request_counts"]["processing"] == 0
                 and finished["results_url"] == "/v1/messages/batches/msgbatch_done/results"
                 and [row["custom_id"] for row in good] == ["first", "second"],
                 "completed Anthropic batch lost results, its URL, or submission order")
        messages = [row["result"]["message"] for row in good]
        _require(all(row["result"]["type"] == "succeeded" for row in good)
                 and [(m["stop_reason"], m["stop_sequence"]) for m in messages]
                 == [("stop_sequence", "</done>"), ("max_tokens", None)]
                 and all(m["usage"]["output_tokens"] == 2 and m["content"][0]["type"] == "text" for m in messages),
                 "JSONL did not translate the chat completions into Anthropic Messages")

        pending = submit("msgbatch_cancel", ("retained", "leased", "queued"))
        cancel_id = pending["id"]
        (job, retained), (late_job, late) = lease(slots=2)
        _require(job == late_job == cancel_id and (retained.custom_id, late.custom_id) == ("retained", "leased"),
                 "cancellation fixture did not establish a completed, leased and queued item")
        complete(job, retained, finish="stop")
        clock.now = 4
        canceled = adapter.cancel_message_batch(cancel_id)
        complete(late_job, late, finish="stop")
        after_late = adapter.get_message_batch(cancel_id)
        stopped = rows(cancel_id)
        _require(canceled == after_late == adapter.cancel_message_batch(cancel_id)
                 and canceled["processing_status"] == "ended" and canceled["cancel_initiated_at"] is not None
                 and canceled["request_counts"]["succeeded"] == 1 and canceled["request_counts"]["canceled"] == 2
                 and canceled["request_counts"]["processing"] == 0 and not lease()
                 and [(row["custom_id"], row["result"]["type"]) for row in stopped]
                 == [("retained", "succeeded"), ("leased", "canceled"), ("queued", "canceled")],
                 "cancellation lost a finished result or let the late result resurrect canceled work")
        return {"dispatch_blocked_by_interactive": blocked, "completed_items": finished["request_counts"]["succeeded"],
                "canceled_items": canceled["request_counts"]["canceled"], "late_results_ignored": canceled == after_late,
                "jsonl_result_rows": len(good) + len(stopped)}
    finally:
        spool.close()


class Waves24RuntimeHarnessV3:
    """Run all four scenarios, keeping failures isolated to the phase that raised."""

    @staticmethod
    def run_all(*, seed: int = 20261201) -> Waves24VerificationReportV3:
        seed = index(seed)
        started = perf_counter()
        phases = []
        for phase, verify in (
            ("legacy_completions_and_fim", _legacy_completions_and_fim),
            ("qos_aging_and_deficit_admission", _qos_aging_and_deficit_admission),
            ("fleet_capacity_topology_study", _fleet_capacity_topology_study),
            ("anthropic_message_batches_lifecycle", _anthropic_message_batches_lifecycle),
        ):
            phase_started = perf_counter()
            try:
                metrics = verify(seed)
            except Exception as exc:
                elapsed = (perf_counter() - phase_started) * 1_000
                phases.append(Wave24PhaseResult(phase, False, elapsed, {}, f"{type(exc).__name__}: {exc}"))
            else:
                phases.append(Wave24PhaseResult(phase, True, (perf_counter() - phase_started) * 1_000, metrics))
        return Waves24VerificationReportV3(
            all(phase.passed for phase in phases), seed, (perf_counter() - started) * 1_000, tuple(phases),
        )

    run_all_phases = run_all


def format_wave_24_markdown(report: Waves24VerificationReportV3) -> str:
    """Render measured CPU timing and phase evidence, not a live-serving claim."""
    status = "PASS" if report.all_passed else "FAIL"
    lines = [
        "# Wave 24 CPU verification", "",
        f"**{status}** · seed {report.seed} · {report.total_duration_ms:.2f} ms", "",
        "| Phase | Result | Duration (ms) | Evidence |", "| --- | --- | ---: | --- |",
    ]
    for phase in report.phases:
        evidence = phase.error or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        evidence = " ".join(evidence.splitlines()).replace("|", r"\|")
        name = " ".join(phase.phase.splitlines()).replace("|", r"\|")
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {name} | {verdict} | {phase.duration_ms:.2f} | {evidence} |")
    return "\n".join(lines) + "\n"
