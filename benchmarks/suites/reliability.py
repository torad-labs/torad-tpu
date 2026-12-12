# cython: annotation_typing=False
"""In-process verification for structured responses, transcripts and SSE pacing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isclose
from operator import index
from time import perf_counter
from typing import Any

from torad_tpu.api.streaming.coalescing import (
    AdaptiveSSECoalescerPolicyV3,
    AdaptiveSSEStreamBufferV3,
    CoalescedSSEFlushV3,
)
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.api.messages import (
    CanonicalizedTranscriptV3,
    ProtocolMessageCanonicalizerV3,
    UnsupportedModalityError,
)
from torad_tpu.api.response_format import (
    NormalizedResponseFormatPlanV3,
    ResponseFormatAndJSONCoordinatorV3,
    ResponseFormatValidationError,
    ValidatedStructuredOutputV3,
)
from benchmarks.suites.streaming import Waves25RuntimeHarnessV3


@dataclass(frozen=True)
class Wave26PhaseResult:
    phase: str
    passed: bool
    duration_ms: float
    metrics: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class Waves26VerificationReportV3:
    passed: bool
    seed: int
    total_duration_ms: float
    phases: tuple[Wave26PhaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-native evidence, with no nonfinite values."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _structured_responses(seed: int) -> dict[str, Any]:
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    schema = {
        "type": "object",
        "required": ["record"],
        "properties": {
            "record": {
                "type": "object",
                "required": ["score", "rating", "note"],
                "properties": {
                    "score": {"type": "integer", "minimum": 0, "maximum": 10},
                    "rating": {
                        "type": "number",
                        "anyOf": [{"maximum": 3}, {"minimum": 5}],
                        "oneOf": [{"maximum": 2}, {"minimum": 2}],
                    },
                    "note": {"type": "string"},
                },
            },
        },
    }
    # Omit additionalProperties: strict mode must reject extras at both levels.
    spec = {"name": "report", "schema": schema, "strict": True}
    object_plan = coordinator.resolve_openai_chat({"type": "json_object"})
    chat_plan = coordinator.resolve_openai_chat({"type": "json_schema", "json_schema": spec})
    responses_plan = coordinator.resolve_openai_responses({"format": {"type": "json_schema", **spec}})

    def validate(plan: NormalizedResponseFormatPlanV3, text: str) -> ValidatedStructuredOutputV3:
        return coordinator.validate_and_extract_output(plan, text)

    record = {"score": seed % 11, "rating": (1.5, 3, 5)[seed % 3], "note": f"résumé {seed}"}
    value = {"record": record}
    clean = json.dumps(value, ensure_ascii=False)
    fenced = f"```json\n{clean}\n```"
    runs = (
        ("json_object", object_plan, fenced, True),
        ("chat_json_schema", chat_plan, clean, False),
        ("responses_json_schema", responses_plan, fenced, True),
    )
    fences = 0
    for label, plan, text, expect_fence in runs:
        schema_mode = label != "json_object"
        _require(plan.mode == ("json_schema" if schema_mode else "json_object") and plan.strict is schema_mode,
                 f"{label} produced the wrong format or strictness")
        result = validate(plan, text)
        _require(result.valid and result.validation_error is None and result.parsed_value == value
                 and result.clean_json_text == clean and result.stripped_markdown_fence is expect_fence,
                 f"{label} did not yield the expected JSON: {result.validation_error}")
        fences += int(result.stripped_markdown_fence)

    invalid_json = (
        ('{"record": NaN}', "invalid JSON constant"),
        ('{"record": {}, "record": {}}', "duplicate JSON property"),
    )
    for text, expected in invalid_json:
        result = validate(object_plan, text)
        _require(not result.valid and expected in (result.validation_error or "")
                 and result.parsed_value is None and result.clean_json_text is None,
                 f"JSON decoder did not reject {expected}: {result.validation_error}")

    strict_cases = (
        ({"record": {**record, "score": -1}}, '$["record"]["score"]: below minimum'),
        ({"record": {**record, "score": 11}}, '$["record"]["score"]: above maximum'),
        ({"record": {**record, "rating": 4}}, '$["record"]["rating"]: no anyOf branch matches'),
        ({"record": {**record, "rating": 2}}, '$["record"]["rating"]: expected exactly one matching oneOf branch'),
        ({"record": {**record, "extra": 0}}, '$["record"]["extra"]: additional property is not allowed'),
        ({**value, "extra": 0}, '$["extra"]: additional property is not allowed'),
    )
    for plan in (chat_plan, responses_plan):
        for invalid, expected in strict_cases:
            result = validate(plan, json.dumps(invalid))
            _require(not result.valid and result.validation_error == expected,
                     f"strict schema missed {expected}: {result.validation_error}")

    try:
        coordinator.resolve_openai_chat({"type": "json_schema", "json_schema": {**spec, "strict": "true"}})
    except ResponseFormatValidationError as exc:
        _require("strict" in str(exc), f"malformed request rejected for the wrong reason: {exc}")
    else:
        raise AssertionError("non-boolean strict flag was accepted")

    return {
        "structured_modes": tuple(run[0] for run in runs), "fences_stripped": fences,
        "invalid_json_rejections": len(invalid_json), "strict_schema_rejections": len(strict_cases),
        "malformed_format_rejected": True,
    }


def _canonical_transcript(seed: int) -> dict[str, Any]:
    canonicalizer = ProtocolMessageCanonicalizerV3()
    task = f"Inspect record {seed}"
    tool_call_id = f"call_{seed}"
    tool_calls = [{
        "id": tool_call_id, "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"id": seed})},
    }]
    messages = [
        {"role": "system", "content": "Be precise."},
        {"role": "developer", "content": [{"type": "text", "text": "Use the fixture."}]},
        {"role": "system", "content": "Cite the result."},
        {"role": "user", "content": [{"type": "input_text", "text": task}, {"type": "text", "text": "Now."}]},
        {"role": "assistant", "content": None, "reasoning_content": "Need a lookup.", "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": tool_call_id, "content": [{"type": "text", "text": "found"}]},
        {"role": "developer", "content": "Report only verified data."},
        {"role": "assistant", "content": [
            {"type": "output_text", "text": "Record found."},
            {"type": "refusal", "refusal": "Cannot infer more."},
        ]},
    ]
    transcript: CanonicalizedTranscriptV3 = canonicalizer.canonicalize_openai_messages(messages)
    canonical = transcript.messages
    _require(tuple((item["role"], item["content"]) for item in canonical) == (
        ("system", "Be precise.\n\nUse the fixture.\n\nCite the result."),
        ("user", task + "\nNow."), ("assistant", None), ("tool", "found"),
        ("system", "Report only verified data."), ("assistant", "Record found.\nCannot infer more."),
    ), "developer mapping, preamble merge or part flattening changed the transcript")
    _require((transcript.developer_roles_mapped, transcript.merged_system_messages,
              transcript.content_arrays_flattened) == (2, 2, 4), "transformation counters disagree with the transcript")
    _require(canonical[2]["tool_calls"] == tool_calls and canonical[2]["tool_calls"][0] is not tool_calls[0]
             and canonical[2]["reasoning_content"] == "Need a lookup." and canonical[3]["tool_call_id"] == tool_call_id,
             "tool-only assistant message or result metadata was lost or aliased")
    prompt = render_inkling2_prompt(canonical)
    rendered_turn = (
        "<|content_thinking|>Need a lookup.<|end_message|>"
        "<|message_model|>lookup<|content_invoke_tool_json|>"
        f'{{"name":"lookup","args":{{"id":{seed}}}}}<|end_message|>'
        "<|content_model_end_sampling|><|message_tool|>lookup<|content_text|>found<|end_message|>"
    )
    _require(rendered_turn in prompt, "tool invocation and linked result no longer render in order")

    rejected = []
    for modality in ("image_url", "input_audio"):
        try:
            canonicalizer.canonicalize_openai_messages([
                messages[0], {"role": "user", "content": [{"type": modality}]},
            ])
        except UnsupportedModalityError as exc:
            _require((exc.modality_type, exc.role, exc.message_index) == (modality, "user", 1),
                     f"wrong diagnostic for rejected modality {modality}: {exc}")
            rejected.append(exc.modality_type)
        else:
            raise AssertionError(f"unsupported modality {modality} was accepted")

    return {
        "developer_roles_mapped": transcript.developer_roles_mapped,
        "merged_leading_system_messages": transcript.merged_system_messages,
        "content_arrays_flattened": transcript.content_arrays_flattened,
        "tool_only_turn_preserved": True, "rejected_modalities": tuple(rejected),
    }


def _adaptive_sse(seed: int) -> dict[str, Any]:
    now = 0.0
    reads = 0

    def clock() -> float:
        nonlocal reads
        reads += 1
        return now

    policy = AdaptiveSSECoalescerPolicyV3(clock=clock)
    streams: list[AdaptiveSSEStreamBufferV3] = []
    first_frames: list[CoalescedSSEFlushV3] = []

    def open_to(count: int) -> None:
        for _ in range(len(streams), count):
            streams.append(policy.open_stream())

    def first_token(stream: AdaptiveSSEStreamBufferV3, chunk: str) -> None:
        before = reads
        _require(stream.push_delta() is None, "an empty delta consumed the first-token flush")
        frame = stream.push_delta(text=chunk)
        _require(frame == CoalescedSSEFlushV3(chunk, "", 1, 0.0, "first_token_ttft") and reads == before,
                 "the first meaningful SSE delta was not emitted immediately")
        first_frames.append(frame)

    try:
        open_to(4)
        low_window = policy.target_window_ms(policy.stats()["active_streams"])
        _require(low_window == 0.0, f"low-concurrency coalescing window was {low_window} ms")
        for i, stream in enumerate(streams):
            first_token(stream, f"first {seed}.{i}")
        _require(streams[0].push_delta(text="next") == CoalescedSSEFlushV3(
            "next", "", 1, 0.0, "unthrottled_low_concurrency",
        ), "the second delta was throttled at low concurrency")

        open_to(24)
        high_window = policy.target_window_ms(policy.stats()["active_streams"])
        _require(high_window == 12.0, f"high-concurrency coalescing window was {high_window} ms")
        for i in range(4, len(streams)):
            first_token(streams[i], f"first {seed}.{i}")

        stream = streams[4]
        _require(stream.push_delta(text="co") is None, "post-first delta did not buffer at high concurrency")
        now = 0.011
        _require(stream.push_delta(text="alesce") is None and stream.flush_if_due() is None,
                 "text escaped before the 12 ms coalescing window")
        now = 0.012
        timer = stream.flush_if_due()
        _require(timer is not None and (timer.text_delta, timer.reasoning_delta, timer.raw_chunks_merged,
                                        timer.flush_reason) == ("coalesce", "", 2, "window_elapsed")
                 and isclose(timer.held_ms, 12.0), "timer did not flush both chunks at the coalescing window")

        suffix = f"β{seed}"
        _require(stream.push_delta(reasoning="think") is None, "reasoning did not buffer")
        forward = stream.push_delta(text="answer")
        _require(forward is not None and forward.flush_reason == "channel_switch",
                 "reasoning-to-text switch did not flush")
        _require(stream.push_delta(text="prior") is None, "text before the next reasoning did not buffer")
        reverse = stream.push_delta(reasoning="again")
        _require(reverse is not None and reverse.flush_reason == "channel_switch",
                 "text-to-reasoning switch did not flush")
        _require(stream.push_delta(reasoning=suffix) is None, "terminal reasoning did not buffer")
        terminal = stream.flush_immediate()
        _require(terminal is not None and terminal.flush_reason == "terminal_or_tool_boundary"
                 and terminal.raw_chunks_merged == 2 and stream.flush_immediate() is None,
                 "terminal flush lost or repeated a buffered frame")

        emitted = tuple(
            (channel, text)
            for frame in (timer, forward, reverse, terminal)
            for channel, text in (("reasoning", frame.reasoning_delta), ("text", frame.text_delta))
            if text
        )
        expected = (
            ("text", "coalesce"), ("reasoning", "think"), ("text", "answer"),
            ("text", "prior"), ("reasoning", "again" + suffix),
        )
        _require(emitted == expected, f"SSE channels changed order or lost data: {emitted!r}")
        stats = policy.stats()
        _require(stats["ttft_immediate_flushes"] == len(first_frames) == 24,
                 "first-token counter disagrees with emitted frames")
    finally:
        for buffer in streams:
            buffer.close()

    active = policy.stats()["active_streams"]
    _require(active == 0, f"{active} streams remained open after close")
    return {
        "low_window_ms": low_window, "high_window_ms": high_window,
        "first_token_immediate_flushes": len(first_frames),
        "first_token_max_hold_ms": max(frame.held_ms for frame in first_frames),
        "channel_switch_flushes": sum(frame.flush_reason == "channel_switch" for frame in (forward, reverse)),
        "terminal_characters_lost": len(expected[-1][1]) - len(terminal.reasoning_delta),
        "active_streams_after_close": active,
    }


def _regression_continuity(seed: int) -> dict[str, Any]:
    report = Waves25RuntimeHarnessV3.run_all_phases(seed=seed)
    failed = [f"{phase.phase}: {phase.error}" for phase in report.phases if not phase.passed]
    _require(report.passed and report.seed == seed and len(report.phases) == 4 and not failed,
             "Wave 25 regression: " + ("; ".join(failed) or "wrong seed, phase count or verdict"))
    continuity, = (phase for phase in report.phases if phase.phase == "wave_24_regression_continuity")
    _require(continuity.metrics.get("wave24_seed") == seed and continuity.metrics.get("wave24_phases_passed") == 4,
             "Wave 25 did not confirm four passing Wave 24 phases at the same seed")
    return {
        "wave25_seed": report.seed, "wave25_phases_passed": sum(phase.passed for phase in report.phases),
        "wave24_seed": continuity.metrics["wave24_seed"],
        "wave24_phases_passed": continuity.metrics["wave24_phases_passed"],
    }


class Waves26RuntimeHarnessV3:
    """Run deterministic CPU scenarios with an independent verdict for each phase."""

    @staticmethod
    def run_all_phases(*, seed: int = 20261201) -> Waves26VerificationReportV3:
        seed = index(seed)
        started = perf_counter()
        phases = []
        for name, verify in (
            ("structured_response_format_and_schema_validation", _structured_responses),
            ("developer_role_and_multimodal_canonicalization", _canonical_transcript),
            ("adaptive_sse_zero_ttft_coalescing", _adaptive_sse),
            ("wave_25_regression_continuity", _regression_continuity),
        ):
            phase_started = perf_counter()
            try:
                metrics = verify(seed)
            except Exception as exc:
                phases.append(Wave26PhaseResult(
                    name, False, (perf_counter() - phase_started) * 1000, {}, f"{type(exc).__name__}: {exc}",
                ))
            else:
                phases.append(Wave26PhaseResult(name, True, (perf_counter() - phase_started) * 1000, metrics))
        return Waves26VerificationReportV3(
            all(phase.passed for phase in phases), seed, (perf_counter() - started) * 1000, tuple(phases),
        )


def format_wave_26_markdown(report: Waves26VerificationReportV3) -> str:
    """Render CPU timing and per-phase evidence as a Markdown table."""
    def cell(text: str) -> str:
        return " ".join(text.splitlines()).replace("|", r"\|")

    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Wave 26 CPU verification", "",
        f"**{status}** · seed {report.seed} · {report.total_duration_ms:.2f} ms", "",
        "| Phase | Result | Duration (ms) | Evidence |", "| --- | --- | ---: | --- |",
    ]
    for phase in report.phases:
        evidence = phase.error or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {cell(phase.phase)} | {verdict} | {phase.duration_ms:.2f} | {cell(evidence)} |")
    return "\n".join(lines) + "\n"
