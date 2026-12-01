# cython: annotation_typing=False
"""ASGI inference proxy for a fleet of interchangeable TPU replicas."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from hashlib import blake2b
from hmac import compare_digest
from threading import Lock
from typing import Any

from anyio import CancelScope
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from .canary_shadow_gate import CanaryShadowGateV3, ShadowComparisonSample
from .fleet_kv_aware_router_bridge import KVAwareSpilloverCoordinatorV3
from .multi_replica_kv_directory import FleetKVPageDirectoryV3, ReplicaKVDigestV3
from .prefix_cache_hot_key_replication_advisor import SelectivePrefixReplicationControllerV3
from .prefix_fleet_router import (
    BoundedLoadConsistentHashRingV3,
    NoHealthyReplicaError,
    ReplicaHealthSnapshot,
    RouteDecision,
    extract_routing_prefix_key,
)
from .slo_telemetry import RollingSLORecorderV3


@dataclass
class UpstreamResponse:
    status_code: int
    headers: dict[str, str]
    json_body: dict[str, Any] | None = None
    sse_stream: AsyncIterator[bytes] | None = None


UpstreamTransportFn = Callable[
    [str, str, dict[str, Any], dict[str, str], bool], Awaitable[UpstreamResponse]
]

_MODELS_PATH = "/v1/models"
_RETRYABLE_STATUSES = {502, 503, 504}
_COUNTERS = ("requests_total", "failover_retries", "spot_503_rescues", "canary_routed", "upstream_errors")
_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
    "content-length", "content-encoding", "host",
}


@dataclass
class FleetGatewayStateV3:
    ring: BoundedLoadConsistentHashRingV3
    replica_urls: dict[str, str]
    slo_recorder: RollingSLORecorderV3
    canary_gate: CanaryShadowGateV3 | None = None
    candidate_url: str | None = None
    kv_directory: FleetKVPageDirectoryV3 = field(default_factory=FleetKVPageDirectoryV3)
    kv_spillover: KVAwareSpilloverCoordinatorV3 | None = None
    hot_prefix_controller: SelectivePrefixReplicationControllerV3 | None = None
    requests_total: int = 0
    failover_retries: int = 0
    spot_503_rescues: int = 0
    canary_routed: int = 0
    upstream_errors: int = 0
    _counter_lock: Any = field(default_factory=Lock, init=False, repr=False)

    def _count(self, *names: str) -> None:
        with self._counter_lock:
            for name in names:
                setattr(self, name, getattr(self, name) + 1)

    def _counters(self) -> dict[str, int]:
        with self._counter_lock:
            return {name: getattr(self, name) for name in _COUNTERS}

    def _acquire_dispatch(
        self, body: dict[str, Any], headers: dict[str, str], attempted_urls: set[str],
    ) -> RouteDecision:
        # This ring version has no public atomic reservation or exclusion API.
        # Supply the request-local view under its lock without changing health,
        # vnode order, or the shared in-flight/affinity accounting.
        key_kind, routing_key = extract_routing_prefix_key(body, headers)
        ring = self.ring
        with ring._lock:
            replicas = ring._replicas
            ring._replicas = {
                rid: snapshot for rid, snapshot in replicas.items()
                if rid in self.replica_urls
                and (snapshot.draining or self.replica_urls[rid] not in attempted_urls)
            }
            try:
                decision = ring._route_locked(key_kind, routing_key, 0)
                rid = decision.replica_id
                ring._local_delta[rid] = ring._local_delta.get(rid, 0) + 1
                return decision
            finally:
                ring._replicas = replicas

    def _mark_draining(self, replica_id: str) -> None:
        with self.ring._lock:
            snapshot = self.ring._replicas.get(replica_id)
            if snapshot is not None:
                snapshot.draining = True

    def _replica_counts(self) -> tuple[int, int]:
        with self.ring._lock:
            snapshots = [
                snap for rid, snap in self.ring._replicas.items() if rid in self.replica_urls
            ]
            return (
                sum(snap.can_accept_new_turns for snap in snapshots),
                sum(snap.draining or snap.preempted for snap in snapshots),
            )

    def _candidate_failure(self, status: int, now: float) -> None:
        # The gate can ingest an unpaired error (no primary TTFT or output).
        # Successful live requests are not shadow comparisons and must not
        # advance a rollout without evidence of equivalent results.
        if self.canary_gate is not None:
            self.canary_gate.record_shadow_comparison(ShadowComparisonSample(
                sample_id="", timestamp=now, is_greedy=False, primary_status=0,
                candidate_status=status, primary_ttft_ms=0.0, candidate_ttft_ms=0.0,
                candidate_max_itl_ms=0.0, primary_tokens=0, candidate_tokens=0,
                exact_prefix_match_tokens=0,
            ))


def _forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
    normalized = {key.lower(): value for key, value in headers.items()}
    nominated = {name.strip().lower() for name in normalized.get("connection", "").split(",")}
    return {key: value for key, value in normalized.items() if key not in _HOP_HEADERS | nominated}


def _matches_key(request: Request, api_key: str | None) -> bool:
    if api_key is None:
        return True
    scheme, _, bearer = request.headers.get("authorization", "").partition(" ")
    expected = api_key.encode()
    return (
        (scheme.lower() == "bearer" and compare_digest(bearer.encode(), expected))
        or compare_digest(request.headers.get("x-api-key", "").encode(), expected)
    )


def _error_body(message: str, kind: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


def _upstream_error(status: int, message: str) -> UpstreamResponse:
    return UpstreamResponse(status, {}, _error_body(message, "api_error"))


def _in_canary_cohort(path: str, body: dict[str, Any], weight: float) -> bool:
    if weight <= 0.0:
        return False
    encoded = json.dumps((path, body), sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(blake2b(encoded, digest_size=8).digest(), "big") < int(weight * (1 << 64))


def _default_transport(client: Any, httpx: Any) -> UpstreamTransportFn:
    async def transport(
        replica_url: str, path: str, body: dict[str, Any], headers: dict[str, str], stream: bool,
    ) -> UpstreamResponse:
        # A bare Request avoids carrying any client cookie-jar state into the
        # next caller's request; it also makes model discovery a real GET.
        request = httpx.Request(
            "GET" if path == _MODELS_PATH else "POST", replica_url + path,
            headers=headers, json=None if path == _MODELS_PATH else body,
        )
        try:
            response = await client.send(request, stream=stream)
            if (
                stream and response.is_success
                and response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                == "text/event-stream"
            ):
                async def chunks() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in response.aiter_bytes():
                            yield chunk
                    finally:
                        with CancelScope(shield=True):
                            await response.aclose()

                return UpstreamResponse(response.status_code, dict(response.headers), sse_stream=chunks())

            try:
                raw = await response.aread()
                payload = None
                if raw:
                    with suppress(ValueError):
                        payload = response.json()
                if isinstance(payload, dict) or response.status_code in (204, 205, 304):
                    return UpstreamResponse(response.status_code, dict(response.headers), payload)
                failure_code = 502 if response.is_success else response.status_code
                failure = _upstream_error(failure_code, "Upstream did not return a JSON object.")
                failure.headers = dict(response.headers)
                return failure
            finally:
                with CancelScope(shield=True):
                    await response.aclose()
        except httpx.TimeoutException:
            raise TimeoutError("Upstream timed out.") from None

    return transport


async def _close_stream(stream: AsyncIterator[bytes] | None) -> None:
    close = getattr(stream, "aclose", None)
    if close is not None:
        with CancelScope(shield=True), suppress(Exception):
            await close()


async def _prepare(
    transport: UpstreamTransportFn,
    url: str, path: str, body: dict[str, Any], headers: dict[str, str], stream: bool,
) -> tuple[UpstreamResponse, bytes | None]:
    upstream_stream = None
    first = None
    try:
        upstream = await transport(url, path, body, headers, stream)
        upstream_stream = upstream.sse_stream
        if upstream_stream is not None:
            if stream and 200 <= upstream.status_code < 300:
                # Do not start the HTTP response while a first read can still
                # fail. Empty chunks do not commit us to this replica.
                async for chunk in upstream_stream:
                    if chunk:
                        first = chunk
                        break
                if first is None:
                    return _upstream_error(502, "Upstream closed before the first stream bytes."), None
            else:
                upstream.sse_stream = None
        return upstream, first
    except TimeoutError:
        return _upstream_error(504, "Upstream timed out."), None
    except Exception:
        return _upstream_error(502, "Upstream connection failed."), None
    finally:
        if first is None:
            await _close_stream(upstream_stream)


def _token_counts(payload: dict[str, Any] | None, counts: dict[str, int]) -> None:
    if not payload:
        return
    message = payload.get("message")
    usage = payload.get("usage")
    if usage is None and isinstance(message, dict):
        usage = message.get("usage")
    if not isinstance(usage, dict):
        return
    prompt_details = usage.get("prompt_tokens_details")
    cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    for key, value in (
        ("prompt_tokens", usage.get("prompt_tokens", usage.get("input_tokens"))),
        ("completion_tokens", usage.get("completion_tokens", usage.get("output_tokens"))),
        ("cached_tokens", usage.get("cache_read_input_tokens", cached)),
    ):
        if isinstance(value, int) and value >= 0:
            counts[key] = value


@dataclass
class _StreamTiming:
    """Read telemetry independently of forwarding; network chunks aren't tokens."""

    buffer: bytes = b""
    skip_line: bool = False
    counts: dict[str, int] = field(default_factory=dict)
    first_token: float | None = None
    last_token: float | None = None
    max_gap_ms: float = 0.0
    upstream_error: bool = False

    def observe(self, chunk: bytes, now: float) -> None:
        # Upstream emits one JSON document per data line. Bound the telemetry
        # buffer, but forward even oversized lines unchanged.
        lines = chunk.split(b"\n")
        for fragment in lines[:-1]:
            if not self.skip_line and len(self.buffer) + len(fragment) <= 64 * 1024:
                self._observe_line(self.buffer + fragment, now)
            self.buffer = b""
            self.skip_line = False
        tail = lines[-1]
        if not self.skip_line:
            if len(self.buffer) + len(tail) <= 64 * 1024:
                self.buffer += tail
            else:
                self.buffer = b""
                self.skip_line = True

    def _observe_line(self, line: bytes, now: float) -> None:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            return
        try:
            payload = json.loads(line[5:])
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        if payload.get("error") or payload.get("type") == "error":
            self.upstream_error = True
        _token_counts(payload, self.counts)
        has_token = payload.get("type") == "content_block_delta"
        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                delta = choice.get("delta") if isinstance(choice, dict) else None
                if isinstance(delta, dict) and any(value for key, value in delta.items() if key != "role"):
                    has_token = True
                    break
        if has_token:
            if self.first_token is None:
                self.first_token = now
            if self.last_token is not None:
                self.max_gap_ms = max(self.max_gap_ms, (now - self.last_token) * 1000.0)
            self.last_token = now


class _FleetStream(StreamingResponse):
    def __init__(
        self, state: FleetGatewayStateV3, upstream: UpstreamResponse, first: bytes,
        replica_id: str, *, candidate: bool, start: float, clock: Callable[[], float],
    ) -> None:
        source = upstream.sse_stream
        assert source is not None
        self.source = source
        self.state = state
        self.replica_id = replica_id
        self.candidate = candidate
        timing = _StreamTiming()
        first_byte_at = clock()

        def stream_failed() -> None:
            state._count("upstream_errors")
            if candidate:
                state._candidate_failure(502, clock())

        async def stream_body() -> AsyncIterator[bytes]:
            timing.observe(first, first_byte_at)
            yield first
            while True:
                try:
                    chunk = await anext(source)
                except StopAsyncIteration:
                    break
                except Exception:
                    stream_failed()
                    raise
                if chunk:
                    timing.observe(chunk, clock())
                    yield chunk
            if timing.upstream_error:
                stream_failed()
                return
            now = clock()
            first_token = timing.first_token if timing.first_token is not None else first_byte_at
            decode_ms = (timing.last_token - first_token) * 1000.0 if timing.last_token is not None else 0.0
            state.slo_recorder.record_request(
                ttft_ms=(first_token - start) * 1000.0, e2e_ms=(now - start) * 1000.0,
                tpot_ms=decode_ms / max(1, timing.counts.get("completion_tokens", 0) - 1),
                max_itl_ms=timing.max_gap_ms, **timing.counts,
            )

        headers = _response_headers(upstream, replica_id)
        headers["content-type"] = "text/event-stream"
        super().__init__(stream_body(), upstream.status_code, headers=headers)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        # Cancellation or a failed send may prevent body_iterator from ever
        # resuming after yield. Own the upstream lease at the ASGI boundary.
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await _close_stream(self.source)
            finally:
                if not self.candidate:
                    self.state.ring.record_local_complete(self.replica_id)


def _response_headers(upstream: UpstreamResponse, replica_id: str) -> dict[str, str]:
    headers = _forward_headers(upstream.headers)
    headers["x-torad-routed-replica"] = replica_id
    return headers


def _json_response(upstream: UpstreamResponse, replica_id: str) -> Response:
    headers = _response_headers(upstream, replica_id)
    if upstream.status_code in (204, 205, 304):
        return Response(status_code=upstream.status_code, headers=headers)
    headers.pop("content-type", None)
    return JSONResponse(
        content=upstream.json_body, status_code=upstream.status_code, headers=headers,
    )


def _prometheus_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _metrics_text(state: FleetGatewayStateV3) -> str:
    lines: list[str] = []
    for name, value in state._counters().items():
        metric = "torad_fleet_gateway_" + name
        if not metric.endswith("_total"):
            metric += "_total"
        lines.extend((f"# TYPE {metric} counter", f"{metric} {value}"))
    ring_stats = state.ring.stats()
    replicas = ring_stats.pop("replicas")
    for name, value in ring_stats.items():
        lines.append(f"torad_fleet_ring_{name} {value}")
    for rid, stats in replicas.items():
        for name, value in stats.items():
            if isinstance(value, bool):
                value = int(value)
            lines.append(f'torad_fleet_replica_{name}{{replica="{_prometheus_label(rid)}"}} {value}')
    if state.canary_gate is not None:
        stats = state.canary_gate.stats()
        lines.append(f'torad_fleet_canary_stage_info{{stage="{_prometheus_label(stats["stage"])}"}} 1')
        for name, value in stats.items():
            if isinstance(value, (int, float)):
                lines.append(f"torad_fleet_canary_{name} {int(value) if isinstance(value, bool) else value}")
    return "\n".join(lines) + "\n" + state.slo_recorder.render_prometheus()


def build_fleet_gateway_app(
    replica_urls: Mapping[str, str],
    *,
    ring: BoundedLoadConsistentHashRingV3 | None = None,
    api_key: str | None = None,
    canary_gate: CanaryShadowGateV3 | None = None,
    candidate_url: str | None = None,
    max_failover_attempts: int = 2,
    upstream_transport_fn: UpstreamTransportFn | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build a single-model fleet proxy; the supplied ring can be health-polled externally."""
    if max_failover_attempts < 0:
        raise ValueError("max_failover_attempts must be nonnegative")
    if api_key == "":
        raise ValueError("api_key must be nonempty if configured")
    urls = {rid: url.rstrip("/") for rid, url in replica_urls.items()}
    if ring is None:
        ring = BoundedLoadConsistentHashRingV3(clock=clock_fn)
    known_ids = ring.stats()["replicas"]
    for rid, url in urls.items():
        if rid not in known_ids:
            ring.upsert_replica(ReplicaHealthSnapshot(rid, url))
    kv_dir = FleetKVPageDirectoryV3(clock=clock_fn, wall_clock=time.time)
    kv_spill = KVAwareSpilloverCoordinatorV3(ring, kv_dir)
    hot_prefix = SelectivePrefixReplicationControllerV3(clock=clock_fn)
    state = FleetGatewayStateV3(
        ring, urls, RollingSLORecorderV3(clock=clock_fn),
        canary_gate, candidate_url.rstrip("/") if candidate_url else None,
        kv_directory=kv_dir, kv_spillover=kv_spill, hot_prefix_controller=hot_prefix,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if upstream_transport_fn is not None:
            yield
            return
        import httpx

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0), trust_env=False) as client:
            app.state.upstream_transport = _default_transport(client, httpx)
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.fleet_gateway = state

    @app.get("/health")
    async def health() -> JSONResponse:
        healthy, draining = state._replica_counts()
        return JSONResponse({
            "healthy_replicas": healthy,
            "draining_replicas": draining,
            "total_replicas": len(state.replica_urls),
            "canary_stage": state.canary_gate.verdict().stage if state.canary_gate is not None else None,
        }, status_code=200 if healthy else 503)

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {
            **state._counters(),
            "ring": state.ring.stats(),
            "slo": state.slo_recorder.snapshot(),
            "canary": state.canary_gate.stats() if state.canary_gate is not None else None,
            "kv_directory": state.kv_directory.stats(),
            "kv_spillover": state.kv_spillover.stats() if state.kv_spillover is not None else None,
            "hot_prefix_replication": (
                state.hot_prefix_controller.stats() if state.hot_prefix_controller is not None else None
            ),
        }

    @app.post("/internal/kv-directory/ingest")
    async def ingest_kv_digest(request: Request) -> Response:
        if not _matches_key(request, api_key):
            return JSONResponse(_error_body("Invalid API key.", "authentication_error"),
                                status_code=401, headers={"WWW-Authenticate": "Bearer"})
        try:
            payload = await request.json()
            digest = ReplicaKVDigestV3.from_dict(payload)
        except ValueError as exc:
            return JSONResponse(_error_body(str(exc), "invalid_request_error"), status_code=400)
        accepted = state.kv_directory.ingest_digest(digest)
        return JSONResponse({"accepted": accepted, "replica_id": digest.replica_id, "epoch": digest.epoch})

    @app.get("/metrics/prometheus")
    async def prometheus() -> PlainTextResponse:
        return PlainTextResponse(_metrics_text(state), media_type="text/plain; version=0.0.4")

    @app.get(_MODELS_PATH)
    @app.post("/v1/chat/completions")
    @app.post("/v1/messages")
    async def proxy(request: Request) -> Response:
        if not _matches_key(request, api_key):
            return JSONResponse(_error_body("Invalid API key.", "authentication_error"),
                                status_code=401, headers={"WWW-Authenticate": "Bearer"})
        path = request.url.path
        inference = request.method == "POST"
        body = {}
        if inference:
            try:
                body = await request.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return JSONResponse(_error_body("Expected a JSON object.", "invalid_request_error"), status_code=400)

        start = clock_fn()
        state._count("requests_total")
        stream = inference and body.get("stream") is True
        request_headers = dict(request.headers)
        upstream_headers = _forward_headers(request_headers)
        transport = upstream_transport_fn if upstream_transport_fn is not None else app.state.upstream_transport
        attempted_urls: set[str] = set()
        last_response = JSONResponse(_error_body("No fleet replica is routable.", "api_error"), status_code=503)
        saw_spot_drain = False

        def finish(upstream: UpstreamResponse, replica_id: str) -> Response:
            if inference and 200 <= upstream.status_code < 300:
                elapsed = (clock_fn() - start) * 1000.0
                counts: dict[str, int] = {}
                _token_counts(upstream.json_body, counts)
                state.slo_recorder.record_request(ttft_ms=elapsed, tpot_ms=0.0, e2e_ms=elapsed, **counts)
            return _json_response(upstream, replica_id)

        if (
            inference and state.candidate_url and state.canary_gate is not None
            and _in_canary_cohort(path, body, state.canary_gate.verdict().traffic_weight)
        ):
            candidate = state.candidate_url
            attempted_urls.add(candidate)
            state._count("canary_routed")
            upstream, first = await _prepare(transport, candidate, path, body, upstream_headers, stream)
            if first is not None:
                return _FleetStream(state, upstream, first, "canary", candidate=True, start=start, clock=clock_fn)
            if upstream.status_code < 500:
                return finish(upstream, "canary")
            state._count("upstream_errors")
            state._candidate_failure(upstream.status_code, clock_fn())
            last_response = _json_response(upstream, "canary")

        for _ in range(max_failover_attempts + 1):
            try:
                decision = state._acquire_dispatch(body, request_headers, attempted_urls)
            except NoHealthyReplicaError:
                break
            rid = decision.replica_id
            handed_off = False
            try:
                url = state.replica_urls[rid]
                if attempted_urls:
                    state._count("failover_retries")
                attempted_urls.add(url)
                upstream, first = await _prepare(transport, url, path, body, upstream_headers, stream)
                status = upstream.status_code
                if status >= 500:
                    state._count("upstream_errors")
                if status == 503:
                    saw_spot_drain = True
                    state._mark_draining(rid)
                if saw_spot_drain and 200 <= status < 300:
                    state._count("spot_503_rescues")
                if first is not None:
                    try:
                        response = _FleetStream(state, upstream, first, rid, candidate=False, start=start, clock=clock_fn)
                    except BaseException:
                        await _close_stream(upstream.sse_stream)
                        raise
                    handed_off = True
                    return response
                if status not in _RETRYABLE_STATUSES:
                    return finish(upstream, rid)
                last_response = _json_response(upstream, rid)
            finally:
                if not handed_off:
                    state.ring.record_local_complete(rid)
        return last_response

    return app
