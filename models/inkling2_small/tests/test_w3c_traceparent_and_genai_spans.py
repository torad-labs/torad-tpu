"""Trace hops and exported spans must preserve correlation without request data."""

import json
import random
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import w3c_traceparent_and_genai_spans as tracing

TRACE = "0af7651916cd43dd8448eb211c80319c"
PARENT = "00f067aa0ba902b7"
HEADER = f"00-{TRACE}-{PARENT}-01"


def exported_spans(batch):
    return [span for resource in batch["resourceSpans"] for scope in resource["scopeSpans"] for span in scope["spans"]]


@pytest.mark.parametrize("version,suffix,flags,expected_out_flags", [
    ("00", "", "00", "00"), ("00", "", "ab", "ab"), ("00", "", "02", "02"),
    ("01", "", "01", "01"), ("fe", "-future-data", "ff", "01"),
])
def test_valid_header_makes_a_fresh_child_and_propagates_as_version_zero(version, suffix, flags, expected_out_flags):
    recorder = tracing.GenAITracePropagatorAndRecorderV3()
    ctx = recorder.parse_or_create_context({
        "TrAcEpArEnT": f" \t{version}-{TRACE}-{PARENT}-{flags}{suffix}\t ",
        "TRACESTATE": " west=1, east=two ",
    })
    assert ctx.inbound_valid and ctx.version == version
    assert ctx.trace_id == TRACE and ctx.parent_span_id == PARENT
    assert re.fullmatch("[0-9a-f]{16}", ctx.span_id) and ctx.span_id not in (PARENT, "0" * 16)
    assert ctx.trace_flags == int(flags, 16) and ctx.sampled is bool(int(flags, 16) & 1)
    assert recorder.format_propagation_headers(ctx) == {
        "traceparent": f"00-{TRACE}-{ctx.span_id}-{expected_out_flags}", "tracestate": "west=1,east=two", "x-trace-id": TRACE,
    }


def test_duplicate_traceparent_and_unsampled_spans_follow_w3c_and_do_not_evict_sampled():
    recorder = tracing.GenAITracePropagatorAndRecorderV3(max_active_spans=1, max_completed_spans=1)
    dup_ctx = recorder.parse_or_create_context({
        "traceparent": HEADER,
        "Traceparent": f"00-{'1' * 32}-{PARENT}-01",
    })
    assert not dup_ctx.inbound_valid
    assert tracing._otlp_attribute("flag", True) == {"key": "flag", "value": {"boolValue": True}}
    _, sampled_handle = recorder.start_span({"traceparent": HEADER}, operation_name="sampled")
    unsampled_ctx, unsampled_handle = recorder.start_span(
        {"traceparent": f"00-{TRACE}-{PARENT}-00"}, operation_name="unsampled",
    )
    assert not unsampled_ctx.sampled
    assert recorder.finish_span(unsampled_handle) is None
    assert recorder.stats()["finish_misses"] == 0
    assert recorder.finish_span(sampled_handle) is not None
    assert [s["name"] for s in exported_spans(recorder.drain_otlp_json_batch())] == ["sampled"]


@pytest.mark.parametrize("header", [
    None, "", f"FF-{TRACE}-{PARENT}-01", f"ff-{TRACE}-{PARENT}-01",
    f"00-{'0' * 32}-{PARENT}-01", f"00-{TRACE}-{'0' * 16}-01",
    f"00-{TRACE.upper()}-{PARENT}-01", f"00-{TRACE}-{PARENT.upper()}-01",
    f"00-{TRACE}-{PARENT}-0A", f"00-{TRACE}-{PARENT}-1", f"00-{TRACE}-{PARENT}-001",
    f"00-{TRACE}-{PARENT}-01-extra", f"01-{TRACE}-{PARENT}-0", f"01-{TRACE}-{PARENT}-019",
    f"01-{TRACE}-{PARENT}-01-\n", HEADER + "\n", HEADER + "," + HEADER,
])
def test_invalid_or_missing_parent_restarts_without_propagating_unrelated_state(header):
    recorder = tracing.GenAITracePropagatorAndRecorderV3()
    headers = {"tracestate": "vendor=previous"}
    if header is not None:
        headers["traceparent"] = header
    ctx = recorder.parse_or_create_context(headers)
    other = recorder.parse_or_create_context(headers)
    assert not ctx.inbound_valid and ctx.version == "00"
    assert ctx.parent_span_id is None and ctx.trace_flags == 1 and ctx.sampled
    assert re.fullmatch("[0-9a-f]{32}", ctx.trace_id) and ctx.trace_id not in ("0" * 32, TRACE, other.trace_id)
    assert re.fullmatch("[0-9a-f]{16}", ctx.span_id) and ctx.span_id not in ("0" * 16, other.span_id)
    assert "tracestate" not in recorder.format_propagation_headers(ctx)


def test_tracestate_is_ascii_and_size_bounded_without_cutting_members():
    recorder = tracing.GenAITracePropagatorAndRecorderV3()
    for state in ("vendor=hello\r\nother=x", "vendor=unicodé", "vendor=ctrl\x7f", "vendor=x\x00"):
        ctx = recorder.parse_or_create_context({"traceparent": HEADER, "tracestate": state})
        assert ctx.inbound_valid and not ctx.tracestate
    entries = [f"v{i}={'x' * 100}" for i in range(10)]
    ctx = recorder.parse_or_create_context({"traceparent": HEADER, "tracestate": ",".join(entries)})
    assert ctx.tracestate == ",".join(entries[:4])
    many = [f"v{i}=x" for i in range(40)]
    ctx = recorder.parse_or_create_context({"traceparent": HEADER, "tracestate": ",".join(many)})
    assert ctx.tracestate == ",".join(many[:32])


def test_completed_span_has_only_semantic_metadata_and_exports_standard_otlp_types():
    recorder = tracing.GenAITracePropagatorAndRecorderV3()
    ctx, handle = recorder.start_span({
        "traceparent": HEADER, "tracestate": "vendor=request-context-secret",
        "Authorization": "Bearer credential-secret", "X-Tenant": "tenant-secret", "prompt": "prompt-secret",
    }, operation_name="generate_content", model="model-x", endpoint="/v1/responses?token=query-secret")
    given = {
        "gen_ai.system": "torad_tpu",
        "gen_ai.operation.name": "generate_content",
        "gen_ai.request.model": "model-x",
        "gen_ai.usage.input_tokens": 17,
        "gen_ai.usage.cached_input_tokens": 11,
        "gen_ai.usage.output_tokens": 8,
        "http.route": "/v1/responses",
        "http.response.status_code": 503,
        "gen_ai.server.time_to_first_token_ms": 3.25,
        "gen_ai.response.finish_reason": "error",
        "server.replica_id": "replica-3",
        "error.type": "backend_unavailable",
    }
    completed = recorder.finish_span(handle, http_status=503, input_tokens=17, cached_input_tokens=11,
                                     output_tokens=8, ttft_ms=3.25, finish_reason="error",
                                     replica_id="replica-3", error_type="backend_unavailable")
    assert completed.trace_id == TRACE and completed.span_id == ctx.span_id and completed.parent_span_id == PARENT
    assert completed.operation_name == "generate_content" and completed.http_status == 503
    assert completed.duration_ms == (completed.end_epoch_ns - completed.start_epoch_ns) / 1_000_000 >= 0
    assert completed.start_epoch_ns > 0 and completed.attributes == given
    assert recorder.finish_span(handle) is None
    completed.attributes["gen_ai.request.model"] = "caller mutation"
    batch = recorder.drain_otlp_json_batch(service_name="inference")
    assert batch["resourceSpans"][0]["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "inference"}},
    ]
    span, = exported_spans(batch)
    assert span["traceId"] == TRACE and span["spanId"] == ctx.span_id and span["parentSpanId"] == PARENT
    assert span["kind"] == 2 and span["name"] == "generate_content" and span["status"]["code"] == 2
    assert span["startTimeUnixNano"] == str(completed.start_epoch_ns)
    assert span["endTimeUnixNano"] == str(completed.end_epoch_ns)
    attrs = {entry["key"]: entry["value"] for entry in span["attributes"]}
    assert attrs["gen_ai.request.model"] == {"stringValue": "model-x"}
    assert attrs["gen_ai.usage.input_tokens"] == {"intValue": "17"}
    assert attrs["gen_ai.server.time_to_first_token_ms"] == {"doubleValue": 3.25}
    assert "-secret" not in json.dumps(batch, allow_nan=False)
    assert "-secret" not in repr(recorder.stats())
    assert not exported_spans(recorder.drain_otlp_json_batch())


def test_active_and_completed_capacity_retains_recent_spans_and_drains_fifo():
    recorder = tracing.GenAITracePropagatorAndRecorderV3(max_active_spans=2, max_completed_spans=2)
    _, oldest = recorder.start_span({}, operation_name="evicted")
    _, second = recorder.start_span({}, operation_name="second")
    _, third = recorder.start_span({}, operation_name="third")
    assert recorder.finish_span(oldest) is None
    assert recorder.finish_span(second) is not None
    assert recorder.finish_span(third, ttft_ms=float("nan")) is not None
    _, fourth = recorder.start_span({}, operation_name="fourth")
    assert recorder.finish_span(fourth) is not None
    assert not exported_spans(recorder.drain_otlp_json_batch(max_spans=0))
    first, = exported_spans(recorder.drain_otlp_json_batch(max_spans=1))
    last, = exported_spans(recorder.drain_otlp_json_batch())
    assert [first["name"], last["name"]] == ["third", "fourth"]
    assert "parentSpanId" not in first
    assert "gen_ai.server.time_to_first_token_ms" not in [entry["key"] for entry in first["attributes"]]
    json.dumps(first, allow_nan=False)
    assert recorder.stats()["active_spans"] == recorder.stats()["buffered_spans"] == 0
    assert recorder.stats()["active_spans_evicted"] == recorder.stats()["completed_spans_evicted"] == 1


def test_mixed_start_finish_and_drain_transitions_match_a_bounded_fifo_model():
    for seed in range(4):
        recorder = tracing.GenAITracePropagatorAndRecorderV3(max_active_spans=4, max_completed_spans=5)
        randomizer = random.Random(seed)
        active, seen, buffered = {}, [], deque(maxlen=5)
        for _ in range(120):
            action = randomizer.randrange(3)
            if action == 0 or not seen:
                ctx, handle = recorder.start_span({"traceparent": HEADER})
                if len(active) == 4:
                    del active[next(iter(active))]
                active[handle] = ctx.span_id
                seen.append(handle)
            elif action == 1:
                handle = randomizer.choice(seen)
                result = recorder.finish_span(handle)
                if handle in active:
                    buffered.append(active.pop(handle))
                    assert result.span_id == buffered[-1]
                else:
                    assert result is None
            else:
                limit = randomizer.randrange(7)
                expected = [buffered.popleft() for _ in range(min(limit, len(buffered)))]
                assert [span["spanId"] for span in exported_spans(recorder.drain_otlp_json_batch(max_spans=limit))] == expected
            stats = recorder.stats()
            assert stats["active_spans"] == len(active) and stats["buffered_spans"] == len(buffered)


def test_parallel_finishes_cannot_enqueue_the_same_span_twice():
    recorder = tracing.GenAITracePropagatorAndRecorderV3()
    with ThreadPoolExecutor(max_workers=12) as executor:
        started = list(executor.map(lambda _: recorder.start_span({"traceparent": HEADER}), range(80)))
        handles = [handle for _, handle in started]
        finished = list(executor.map(recorder.finish_span, handles * 3))
    spans = exported_spans(recorder.drain_otlp_json_batch())
    assert len(spans) == sum(item is not None for item in finished) == 80
    assert {span["spanId"] for span in spans} == {ctx.span_id for ctx, _ in started}
    assert {span["traceId"] for span in spans} == {TRACE}


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "w3c_traceparent_and_genai_spans.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(tracing.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
