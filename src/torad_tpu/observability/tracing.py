# cython: annotation_typing=False
"""W3C Trace Context Level 1 and bounded OTLP/HTTP JSON span recording."""

from __future__ import annotations

import math
import re
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any


_TRACEPARENT = re.compile(r"([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})")
_STATE_MEMBER = re.compile(
    r"([a-z][a-z0-9_*/-]{0,255}|[a-z0-9][a-z0-9_*/-]{0,240}@[a-z][a-z0-9_*/-]{0,13})"
    r"=[\x20-\x2b\x2d-\x3c\x3e-\x7e]{0,255}[\x21-\x2b\x2d-\x3c\x3e-\x7e]"
)
_ZERO_TRACE = "0" * 32
_ZERO_SPAN = "0" * 16


@dataclass(frozen=True)
class W3CTraceContextV3:
    version: str
    trace_id: str
    parent_span_id: str | None
    span_id: str
    trace_flags: int
    tracestate: str
    sampled: bool
    inbound_valid: bool


@dataclass(frozen=True)
class CompletedGenAISpanV3:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    operation_name: str
    start_epoch_ns: int
    end_epoch_ns: int
    duration_ms: float
    http_status: int
    attributes: dict[str, Any]


@dataclass(frozen=True)
class _ActiveSpan:
    trace_id: str
    parent_span_id: str | None
    operation_name: str
    model: str
    route: str
    start_epoch_ns: int
    start_monotonic_ns: int


def _nonzero_id(size: int, exclude: str | None = None) -> str:
    zero = _ZERO_SPAN if size == 8 else _ZERO_TRACE
    while True:
        value = secrets.token_hex(size)
        if value != zero and value != exclude:
            return value


def _parse_parent(header: str | None) -> tuple[str, str, str, int] | None:
    if header is None or "\r" in header or "\n" in header or "," in header:
        return None
    header = header.strip(" \t")
    if len(header) < 55:
        return None
    match = _TRACEPARENT.fullmatch(header, 0, 55)
    if match is None:
        return None
    version, trace_id, parent_id, flags = match.groups()
    if version == "ff" or trace_id == _ZERO_TRACE or parent_id == _ZERO_SPAN:
        return None
    if len(header) > 55 and (
        version == "00" or header[55] != "-" or not (header.isascii() and header.isprintable())
    ):
        return None
    return version, trace_id, parent_id, int(flags, 16)


def _clean_tracestate(fields: list[str]) -> str:
    members: list[str] = []
    seen: set[str] = set()
    byte_count = 0
    for field in fields:
        for part in field.split(","):
            member = part.strip(" \t")
            if not member:
                continue
            match = _STATE_MEMBER.fullmatch(member)
            if match is None or match[1] in seen:
                return ""
            seen.add(match[1])
            byte_count += len(member) + bool(members)
            members.append(member)
            if len(members) == 32:
                break
        if len(members) == 32:
            break

    # Remove whole entries, preferring large entries when space is tight.
    for index in range(len(members) - 1, -1, -1):
        if byte_count <= 512:
            break
        if len(members[index]) > 128:
            byte_count -= len(members.pop(index)) + bool(members)
    while byte_count > 512:
        byte_count -= len(members.pop()) + bool(members)
    return ",".join(members)


def _otlp_attribute(key: str, value: str | bool | int | float) -> dict[str, Any]:
    typed: dict[str, Any]
    if isinstance(value, str):
        typed = {"stringValue": value}
    elif isinstance(value, bool):
        typed = {"boolValue": value}
    elif isinstance(value, int):
        typed = {"intValue": str(int(value))}
    else:
        typed = {"doubleValue": value}
    return {"key": key, "value": typed}


def _otlp_span(span: CompletedGenAISpanV3) -> dict[str, Any]:
    result = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.operation_name,
        "kind": 2,  # SPAN_KIND_SERVER
        "startTimeUnixNano": str(span.start_epoch_ns),
        "endTimeUnixNano": str(span.end_epoch_ns),
        "attributes": [_otlp_attribute(key, value) for key, value in span.attributes.items()],
    }
    if span.parent_span_id is not None:
        result["parentSpanId"] = span.parent_span_id
    if span.http_status >= 500 or "error.type" in span.attributes:
        result["status"] = {"code": 2}  # STATUS_CODE_ERROR
    return result


class GenAITracePropagatorAndRecorderV3:
    """Record bounded server-span metadata and preserve inbound sampling flags.

    The supplied model, route, finish reason, replica and error type are
    telemetry labels, not user text or exception messages. Incoming headers
    and tracestate are not retained in the active or completed span buffers.
    """

    def __init__(self, *, max_active_spans: int = 8192, max_completed_spans: int = 2048) -> None:
        if type(max_active_spans) is not int or max_active_spans <= 0:
            raise ValueError("max_active_spans must be a positive integer")
        if type(max_completed_spans) is not int or max_completed_spans <= 0:
            raise ValueError("max_completed_spans must be a positive integer")
        self._active_limit = max_active_spans
        self._active: OrderedDict[str, _ActiveSpan] = OrderedDict()
        self._unsampled: OrderedDict[str, None] = OrderedDict()
        self._completed: deque[CompletedGenAISpanV3] = deque(maxlen=max_completed_spans)
        self._lock = Lock()
        self._counts = dict.fromkeys((
            "spans_started", "spans_finished", "spans_drained", "spans_unsampled_skipped",
            "active_spans_evicted", "completed_spans_evicted", "finish_misses",
        ), 0)

    def parse_or_create_context(self, headers: Mapping[str, str]) -> W3CTraceContextV3:
        parent = None
        parent_count = 0
        state_fields = []
        for key, value in headers.items():
            lower = key.lower()
            if lower == "traceparent":
                parent_count += 1
                parent = value if parent_count == 1 else None
            elif lower == "tracestate":
                state_fields.append(value)

        inbound = _parse_parent(parent) if parent_count == 1 else None
        if inbound is None:
            return W3CTraceContextV3("00", _nonzero_id(16), None, _nonzero_id(8), 1, "", True, False)
        version, trace_id, parent_id, flags = inbound
        return W3CTraceContextV3(
            version, trace_id, parent_id, _nonzero_id(8, parent_id),
            flags, _clean_tracestate(state_fields), bool(flags & 1), True,
        )

    def format_propagation_headers(self, ctx: W3CTraceContextV3) -> dict[str, str]:
        out_flags = ctx.trace_flags if ctx.version == "00" else (ctx.trace_flags & 0x01)
        result = {
            "traceparent": f"00-{ctx.trace_id}-{ctx.span_id}-{out_flags:02x}",
            "x-trace-id": ctx.trace_id,
        }
        if ctx.tracestate:
            result["tracestate"] = ctx.tracestate
        return result

    def start_span(
        self, headers: Mapping[str, str], *, operation_name: str = "chat",
        model: str = "inkling-2-small", endpoint: str = "/v1/chat/completions",
    ) -> tuple[W3CTraceContextV3, str]:
        ctx = self.parse_or_create_context(headers)
        if not ctx.sampled:
            with self._lock:
                while ctx.span_id in self._active or ctx.span_id in self._unsampled:
                    ctx = replace(ctx, span_id=_nonzero_id(8, ctx.parent_span_id))
                if len(self._unsampled) >= self._active_limit:
                    self._unsampled.popitem(last=False)
                self._unsampled[ctx.span_id] = None
                self._counts["spans_unsampled_skipped"] += 1
            return ctx, ctx.span_id
        active = _ActiveSpan(
            ctx.trace_id, ctx.parent_span_id, operation_name, model,
            endpoint.partition("?")[0].partition("#")[0], time.time_ns(), time.monotonic_ns(),
        )
        with self._lock:
            while ctx.span_id in self._active or ctx.span_id in self._unsampled:
                ctx = replace(ctx, span_id=_nonzero_id(8, ctx.parent_span_id))
            if len(self._active) == self._active_limit:
                self._active.popitem(last=False)
                self._counts["active_spans_evicted"] += 1
            self._active[ctx.span_id] = active
            self._counts["spans_started"] += 1
        return ctx, ctx.span_id

    def finish_span(
        self, span_handle: str, *, http_status: int = 200, input_tokens: int = 0,
        cached_input_tokens: int = 0, output_tokens: int = 0, ttft_ms: float | None = None,
        finish_reason: str | None = None, replica_id: str | None = None, error_type: str | None = None,
    ) -> CompletedGenAISpanV3 | None:
        with self._lock:
            if self._unsampled.pop(span_handle, ...) is None:
                return None
            active = self._active.pop(span_handle, None)
            if active is None:
                self._counts["finish_misses"] += 1
                return None

        # Anchor elapsed monotonic time to the start epoch so a wall-clock
        # adjustment cannot create negative or inconsistent span durations.
        elapsed_ns = time.monotonic_ns() - active.start_monotonic_ns
        attrs = {
            "gen_ai.system": "torad_tpu",
            "gen_ai.operation.name": active.operation_name,
            "gen_ai.request.model": active.model,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.cached_input_tokens": cached_input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "http.route": active.route,
            "http.response.status_code": http_status,
        }
        if ttft_ms is not None and math.isfinite(ttft_ms) and ttft_ms >= 0:
            attrs["gen_ai.server.time_to_first_token_ms"] = float(ttft_ms)
        if finish_reason is not None:
            attrs["gen_ai.response.finish_reason"] = finish_reason
        if replica_id is not None:
            attrs["server.replica_id"] = replica_id
        if error_type is not None:
            attrs["error.type"] = error_type

        span = CompletedGenAISpanV3(
            active.trace_id, span_handle, active.parent_span_id, active.operation_name,
            active.start_epoch_ns, active.start_epoch_ns + elapsed_ns, elapsed_ns / 1_000_000,
            http_status, attrs,
        )
        with self._lock:
            if len(self._completed) == self._completed.maxlen:
                self._counts["completed_spans_evicted"] += 1
            self._completed.append(span)
            self._counts["spans_finished"] += 1
        return replace(span, attributes=attrs.copy())

    def drain_otlp_json_batch(
        self, *, max_spans: int = 256, service_name: str = "torad-tpu-serving",
    ) -> dict[str, Any]:
        if type(max_spans) is not int or max_spans < 0:
            raise ValueError("max_spans must be a nonnegative integer")
        with self._lock:
            spans = [self._completed.popleft() for _ in range(min(max_spans, len(self._completed)))]
            self._counts["spans_drained"] += len(spans)
        if not spans:
            return {"resourceSpans": []}
        return {"resourceSpans": [{
            "resource": {"attributes": [_otlp_attribute("service.name", service_name)]},
            "scopeSpans": [{
                "scope": {"name": "torad_tpu.gen_ai"},
                "spans": [_otlp_span(span) for span in spans],
            }],
        }]}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self._counts, "active_spans": len(self._active), "buffered_spans": len(self._completed)}


W3CTraceparentAndGenAISpanRecorderV3 = GenAITracePropagatorAndRecorderV3
