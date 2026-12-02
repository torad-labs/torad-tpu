"""Drive the ASGI gateway against in-memory upstreams (no TPU or sockets)."""

import asyncio
from dataclasses import replace
import gc
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from models.inkling2_small.serving import fleet_proxy_gateway as gateway
from models.inkling2_small.serving.canary_shadow_gate import (
    CanaryShadowGateV3,
    ShadowComparisonSample,
)
from models.inkling2_small.serving.prefix_fleet_router import (
    BoundedLoadConsistentHashRingV3,
    ReplicaHealthSnapshot,
)


URLS = {"a": "http://a", "b": "http://b", "c": "http://c"}
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
BODY = {"model": "inkling", "messages": [{"role": "user", "content": "Warm prefix"}]}
FIRST = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
LAST = b"data: [DONE]\n\n"


def result(status=200, **payload):
    return gateway.UpstreamResponse(status, {}, payload)


def make_ring(urls=URLS):
    ring = BoundedLoadConsistentHashRingV3()
    for rid, url in urls.items():
        ring.upsert_replica(ReplicaHealthSnapshot(rid, url))
    return ring


def local_load(ring):
    return {rid: row["local_inflight_delta"] for rid, row in ring.stats()["replicas"].items()}


def test_model_discovery_and_both_inference_protocols_require_auth_and_proxy():
    calls = []

    async def transport(url, path, body, headers, stream):
        calls.append((url, path, body, headers, stream))
        if path == "/v1/models":
            return result(object="list", data=[{"id": "inkling", "object": "model"}])
        return result(protocol=path)

    app = gateway.build_fleet_gateway_app({"a": URLS["a"]}, api_key="secret", upstream_transport_fn=transport)
    with TestClient(app) as client:
        assert client.get("/health").json()["healthy_replicas"] == 1
        assert client.get("/v1/models").status_code == 401
        assert client.post(CHAT, json=BODY, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post(MESSAGES, json=BODY).status_code == 401
        assert not calls
        assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).json()["data"][0]["id"] == "inkling"
        assert client.post(CHAT, json=BODY, headers={"Authorization": "bearer secret"}).json() == {"protocol": CHAT}
        assert client.post(MESSAGES, json=BODY, headers={
            "x-api-key": "secret", "anthropic-version": "2023-06-01",
        }).json() == {"protocol": MESSAGES}
        assert calls[-1][2] == BODY
        assert calls[-1][3]["anthropic-version"] == "2023-06-01"
        assert client.post(CHAT, json=[], headers={"x-api-key": "secret"}).status_code == 400


def test_same_session_keeps_replica_and_observes_gateway_slo():
    async def transport(url, path, body, headers, stream):
        return result(usage={"prompt_tokens": 4, "completion_tokens": 2}, replica=url)

    ring = make_ring()
    app = gateway.build_fleet_gateway_app(URLS, ring=ring, upstream_transport_fn=transport)
    with TestClient(app) as client:
        headers = {"x-torad-session-id": "one-session"}
        first = client.post(CHAT, headers=headers, json=BODY)
        turn = client.post(MESSAGES, headers=headers, json={**BODY, "messages": []})
        assert first.json()["replica"] == turn.json()["replica"]
        assert first.headers["x-torad-routed-replica"] == turn.headers["x-torad-routed-replica"]
        metrics = client.get("/metrics").json()
        assert metrics["requests_total"] == 2
        assert metrics["ring"]["sticky_hits"] == 1
        assert metrics["slo"]["sample_count"] == 2
        assert metrics["slo"]["completion_tokens"] == 4
        assert "torad_fleet_gateway_requests_total 2" in client.get("/metrics/prometheus").text
    assert not any(local_load(ring).values())


def test_spot_503_is_excluded_from_future_turns_and_rescued_once():
    calls = []

    async def transport(url, path, body, headers, stream):
        calls.append(url)
        return result(503, error={"message": "draining"}) if len(calls) == 1 else result(replica=url)

    app = gateway.build_fleet_gateway_app(URLS, upstream_transport_fn=transport)
    with TestClient(app) as client:
        before = client.post(CHAT, json=BODY)
        after = client.post(CHAT, json=BODY)
        assert before.status_code == after.status_code == 200
        assert calls[0] != calls[1] == calls[2]
        health = client.get("/health")
        assert health.json() == {
            "healthy_replicas": 2, "draining_replicas": 1, "total_replicas": 3,
            "canary_stage": None,
        }
        metrics = client.get("/metrics").json()
        assert metrics["spot_503_rescues"] == metrics["failover_retries"] == metrics["upstream_errors"] == 1


def test_only_one_draining_replica_returns_503_without_an_extra_attempt():
    calls = []

    async def transport(url, path, body, headers, stream):
        calls.append(url)
        return gateway.UpstreamResponse(503, {"retry-after": "12"}, {"error": {"message": "draining"}})

    app = gateway.build_fleet_gateway_app({"a": URLS["a"]}, upstream_transport_fn=transport)
    with TestClient(app) as client:
        failed = client.post(CHAT, json=BODY)
        assert failed.status_code == client.get("/health").status_code == 503
        assert failed.headers["retry-after"] == "12"
        assert client.post(CHAT, json=BODY).status_code == 503
        assert calls == [URLS["a"]]
        assert client.get("/metrics").json()["spot_503_rescues"] == 0


@pytest.mark.parametrize("first_failure", [502, 504, ConnectionError("upstream offline")])
def test_failover_only_attempts_distinct_routable_replicas_within_budget(first_failure):
    calls = []
    ring = make_ring()
    ring.upsert_replica(ReplicaHealthSnapshot("c", URLS["c"], draining=True))

    async def transport(url, path, body, headers, stream):
        calls.append(url)
        if len(calls) == 1:
            if isinstance(first_failure, Exception):
                raise first_failure
            return result(first_failure)
        return result(504)

    app = gateway.build_fleet_gateway_app(URLS, ring=ring, max_failover_attempts=1, upstream_transport_fn=transport)
    with TestClient(app) as client:
        assert client.post(CHAT, json=BODY).status_code == 504
        assert set(calls) == {URLS["a"], URLS["b"]}
        assert client.get("/metrics").json()["failover_retries"] == 1
    assert not any(local_load(ring).values())


@pytest.mark.parametrize("status", [400, 429, 500])
def test_primary_non_retryable_responses_pass_through(status):
    calls = []

    async def transport(url, path, body, headers, stream):
        calls.append(url)
        return result(status, error={"message": "original"})

    with TestClient(gateway.build_fleet_gateway_app(URLS, upstream_transport_fn=transport)) as client:
        response = client.post(CHAT, json={**BODY, "stream": True})
        assert response.status_code == status
        assert response.json() == {"error": {"message": "original"}}
        assert client.get("/metrics").json()["failover_retries"] == 0
    assert len(calls) == 1


def test_stream_can_fail_before_first_nonempty_chunk_and_preserves_winning_bytes():
    calls = []
    closed = []
    ring = make_ring()

    async def transport(url, path, body, headers, stream):
        calls.append(url)
        assert stream
        is_first = len(calls) == 1
        rid = url.rsplit("/", 1)[-1]

        async def chunks():
            try:
                assert local_load(ring)[rid] == 1
                if is_first:
                    yield b""
                    raise ConnectionError("closed before first byte")
                yield FIRST[:8]
                assert local_load(ring)[rid] == 1
                yield FIRST[8:]
                yield LAST
            finally:
                closed.append(url)

        return gateway.UpstreamResponse(200, {"Content-Type": "text/event-stream"}, sse_stream=chunks())

    app = gateway.build_fleet_gateway_app(URLS, ring=ring, upstream_transport_fn=transport)
    with TestClient(app) as client:
        response = client.post(CHAT, json={**BODY, "stream": True})
        assert response.content == FIRST + LAST
        assert response.headers["content-type"] == "text/event-stream"
        assert response.headers["x-torad-routed-replica"] == calls[-1].rsplit("/", 1)[-1]
        assert len(set(calls)) == 2 and closed == calls
    assert not any(local_load(ring).values())


@pytest.mark.parametrize("client_disconnect", [False, True])
def test_after_start_stream_never_retries_and_releases_its_dispatch(client_disconnect):
    ring = make_ring()
    calls = []
    closed = []

    async def transport(url, path, body, headers, stream):
        calls.append(url)

        async def chunks():
            try:
                yield FIRST
                raise ConnectionError("closed after data")
            finally:
                closed.append(url)

        return gateway.UpstreamResponse(200, {}, sse_stream=chunks())

    app = gateway.build_fleet_gateway_app(URLS, ring=ring, upstream_transport_fn=transport)

    async def request():
        import json
        sent = []
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": json.dumps({**BODY, "stream": True}).encode()}
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)
            if client_disconnect and message.get("body") == FIRST:
                raise OSError("client disconnected")

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": CHAT, "root_path": "", "query_string": b"", "headers": [],
        }
        with pytest.raises(Exception):
            await app(scope, receive, send)
        assert sent[0]["status"] == 200
        assert sent[1]["body"] == FIRST
        assert not any(message.get("body") == LAST for message in sent)

    asyncio.run(request())
    assert len(calls) == 1 and closed == calls
    assert not any(local_load(ring).values())


def make_gate(samples_per_stage):
    gate = CanaryShadowGateV3(min_samples_per_stage=samples_per_stage)
    gate.record_probe_results(total_probes=3, passed_probes=3)
    for i in range(samples_per_stage):
        gate.record_shadow_comparison(ShadowComparisonSample(
            str(i), 0.0, False, 200, 200, 0.0, 0.0, 1.0, 1, 1, 1,
        ))
    assert gate.verdict().traffic_weight == 0.10
    return gate


def test_canary_split_is_deterministic_and_candidate_500_falls_back_and_counts():
    gate = make_gate(20)
    fail = False

    async def transport(url, path, body, headers, stream):
        if url == "http://candidate" and fail:
            return result(500)
        return result(replica=url)

    app = gateway.build_fleet_gateway_app(
        {"a": URLS["a"]}, canary_gate=gate, candidate_url="http://candidate",
        max_failover_attempts=0, upstream_transport_fn=transport,
    )
    with TestClient(app) as client:
        requests = [{**BODY, "metadata": {"session_id": str(i)}} for i in range(80)]
        routed = [client.post(CHAT, json=body).json()["replica"] for body in requests]
        assert 0 < routed.count("http://candidate") < len(routed)
        assert routed == [
            client.post(MESSAGES, json={**body, "messages": [{"role": "user", "content": "Changed"}]})
            .json()["replica"] for body in requests
        ]
        fail = True
        chosen = requests[routed.index("http://candidate")]
        assert client.post(CHAT, json=chosen).json()["replica"] == URLS["a"]
        metrics = client.get("/metrics").json()
        assert metrics["canary_routed"] == 2 * routed.count("http://candidate") + 1
        assert metrics["canary"]["candidate_5xx_rate"] > 0
        assert client.get("/health").json()["canary_stage"] == "canary_10pct"


def test_default_transport_uses_get_and_preserves_sse_and_safe_headers(monkeypatch):
    requests = []
    real_client = httpx.AsyncClient

    class UpstreamStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield FIRST
            yield LAST

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "inkling"}]})
        return httpx.Response(200, headers={
            "content-type": "text/event-stream", "connection": "x-private-hop",
            "x-private-hop": "never", "x-request-id": "upstream-id",
        }, stream=UpstreamStream())

    def make_client(*args, **kwargs):
        return real_client(*args, **kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    with TestClient(gateway.build_fleet_gateway_app({"a": URLS["a"]})) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == "inkling"
        response = client.post(CHAT, json={**BODY, "stream": True}, headers={
            "connection": "x-private-hop", "x-private-hop": "never",
        })
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/v1/models"), ("POST", CHAT)]
    # The replica may hold stream headers until admission: wait as long as the
    # forwarded budget (600 s by default), not a fixed shorter cap.
    budget_s = int(requests[-1].headers["x-torad-remaining-budget-ms"]) / 1000
    assert budget_s > 120
    assert requests[-1].extensions["timeout"]["read"] == pytest.approx(budget_s)
    assert requests[-1].headers["host"] == "a"
    assert "x-private-hop" not in requests[-1].headers
    assert response.content == FIRST + LAST
    assert response.headers["x-request-id"] == "upstream-id"
    assert "x-private-hop" not in response.headers


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/responses", "/v1/messages/count_tokens"])
def test_additional_inference_routes_forward(path):
    async def transport(url, actual_path, body, headers, stream):
        return result(path=actual_path, body=body)

    app = gateway.build_fleet_gateway_app({"a": URLS["a"]}, upstream_transport_fn=transport)
    with TestClient(app) as client:
        response = client.post(path, json=BODY)
    assert response.status_code == 200 and response.json() == {"path": path, "body": BODY}


def test_proxy_traces_and_spends_remaining_budget_on_each_attempt():
    class Clock:
        now = 5.0

        def __call__(self):
            return self.now

    clock = Clock()
    calls = []
    trace_id, parent = "10" * 16, "20" * 8

    async def transport(url, path, body, headers, stream):
        calls.append(httpx.Headers(headers))
        if len(calls) == 1:
            clock.now += 0.25
            return result(502)
        return result(usage={"input_tokens": 4, "output_tokens": 2})

    app = gateway.build_fleet_gateway_app(URLS, clock_fn=clock, upstream_transport_fn=transport)
    with TestClient(app) as client:
        assert client.post(CHAT, json=BODY, headers={"X-Request-Timeout-S": "0"}).status_code == 504
        assert not calls
        response = client.post(CHAT, json={**BODY, "model": "private-fixture-prompt"}, headers={
            "Traceparent": f"00-{trace_id}-{parent}-01", "Tracestate": "vendor=opaque, vendor=duplicate",
            "X-Request-Timeout-S": "1", "X-Torad-KV-Donor-Replicas": "untrusted",
        })
        assert response.status_code == 200
        assert len(calls) == 2
        assert all("tracestate" not in h and "x-torad-kv-donor-replicas" not in h for h in calls)
        assert all(h["traceparent"] == response.headers["traceparent"] for h in calls)
        child = response.headers["traceparent"].split("-")
        assert child[:2] == ["00", trace_id] and child[2] != parent and child[3] == "01"
        remaining = [int(h["x-torad-remaining-budget-ms"]) for h in calls]
        assert remaining == [950, 700]
        metrics = client.get("/metrics").json()
        assert metrics["trace_recorder"]["spans_finished"] == 2
        assert metrics["deadline_propagator"]["propagations"] >= 2
    batch = app.state.fleet_gateway.trace_recorder.drain_otlp_json_batch()
    spans = batch["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 2 and spans[-1]["parentSpanId"] == parent
    assert "private-fixture-prompt" not in json.dumps(batch)
    attrs = {row["key"]: row["value"] for row in spans[-1]["attributes"]}
    assert attrs["gen_ai.usage.input_tokens"] == {"intValue": "4"}


def test_gateway_published_kv_digest_is_auth_scoped_and_moves_live_dispatch():
    from models.inkling2_small.serving.multi_replica_kv_directory import ReplicaKVDigestV3

    clock = lambda: 10.0
    ring = make_ring(URLS)
    calls = []

    async def transport(url, path, body, headers, stream):
        calls.append((url, httpx.Headers(headers)))
        return result(replica=url)

    app = gateway.build_fleet_gateway_app(
        URLS, ring=ring, api_key="request-key", admin_api_key="admin-key",
        upstream_transport_fn=transport, clock_fn=clock,
    )
    key = {"x-api-key": "request-key", "x-session-id": "warm-session"}
    hashes = [bytes([i]).hex() for i in range(8)]
    with TestClient(app) as client:
        primary = client.post(CHAT, json=BODY, headers=key).headers["x-torad-routed-replica"]
        peer = next(rid for rid in URLS if rid != primary)
        for rid, pages in ((primary, hashes[:1]), (peer, hashes)):
            digest = ReplicaKVDigestV3.from_page_hashes(rid, pages, created_at=clock()).to_dict()
            assert client.post("/internal/kv-directory/publish", headers=key, json=digest).status_code == 401
            assert client.post("/internal/kv-directory/publish", headers={"x-api-key": "admin-key"},
                               json=digest).json()["accepted"]
        warm_key = {**key, "X-Torad-KV-Page-Hashes": ",".join(hashes)}
        assert client.post(CHAT, json=BODY, headers=warm_key).headers["x-torad-routed-replica"] == peer
        with ring._lock:
            snapshot = ring._replicas[peer]
        ring.upsert_replica(replace(snapshot, active_decode_sessions=snapshot.max_batch_size))
        assert client.post(CHAT, json=BODY, headers=warm_key).headers["x-torad-routed-replica"] != peer
        assert calls[-1][1]["x-torad-kv-donor-replicas"] == peer
        metrics = client.get("/metrics").json()
        assert metrics["kv_spillover"]["plans_by_strategy"]["redirected_to_warm_peer"] == 1
        assert metrics["hot_prefix_replication"]["acquires"] >= 3
        assert metrics["hot_prefix_replication"]["active_leases"] == 0


def test_digest_publisher_requires_explicit_local_trust_without_keys():
    from models.inkling2_small.serving.multi_replica_kv_directory import ReplicaKVDigestV3

    digest = ReplicaKVDigestV3.from_page_hashes("a", [b"a"]).to_dict()
    for trusted in (False, True):
        app = gateway.build_fleet_gateway_app({"a": URLS["a"]}, trusted_local_fleet=trusted)
        with TestClient(app) as client:
            response = client.post("/internal/kv-directory/publish", json=digest)
            assert response.status_code == (200 if trusted else 403)


def test_unstarted_response_closes_stream_and_releases_both_leases():
    ring = make_ring(URLS)
    closed = []

    async def run():
        async def chunks():
            try:
                yield FIRST
            finally:
                closed.append(True)

        async def transport(url, path, body, headers, stream):
            return gateway.UpstreamResponse(200, {}, sse_stream=chunks())

        app = gateway.build_fleet_gateway_app(URLS, ring=ring, upstream_transport_fn=transport)
        state = app.state.fleet_gateway
        endpoint = next(route.endpoint for route in app.routes if route.path == CHAT)

        async def receive():
            return {"type": "http.request", "body": json.dumps({**BODY, "stream": True}).encode()}

        request = Request({"type": "http", "method": "POST", "path": CHAT,
                           "scheme": "http", "headers": []}, receive)
        response = await endpoint(request)
        assert response.status_code == 200 and sum(local_load(ring).values()) == 1
        assert state.hot_prefix_controller.stats()["active_leases"] == 1
        del response
        gc.collect()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert closed == [True] and not any(local_load(ring).values())
        assert state.hot_prefix_controller.stats()["active_leases"] == 0
        assert state.trace_recorder.stats()["active_spans"] == 0

    asyncio.run(run())


def test_stream_close_accounts_for_final_usage_line_without_newline():
    async def chunks():
        yield FIRST
        yield b'data: {"usage":{"input_tokens":7,"output_tokens":3}}'

    async def transport(*args):
        return gateway.UpstreamResponse(200, {}, sse_stream=chunks())

    app = gateway.build_fleet_gateway_app(URLS, upstream_transport_fn=transport)
    with TestClient(app) as client:
        response = client.post(CHAT, json={**BODY, "stream": True})
        assert response.status_code == 200 and response.content.endswith(b'3}}')
        metrics = client.get("/metrics").json()
    assert metrics["slo"]["completion_tokens"] == 3
    assert metrics["trace_recorder"]["spans_finished"] == 1


def test_closed_loop_canary_weight_routes_live_and_failure_rolls_back():
    from models.inkling2_small.serving.canary_rollout_step_controller import (
        CanaryRampStageSpecV3, ClosedLoopCanaryRolloutControllerV3,
    )

    controller = ClosedLoopCanaryRolloutControllerV3((CanaryRampStageSpecV3("live", 1.0, 0, 0.0),))
    failed = False

    async def transport(url, path, body, headers, stream):
        return result(500 if failed and url == "http://candidate" else 200, replica=url)

    app = gateway.build_fleet_gateway_app(
        {"a": URLS["a"]}, candidate_url="http://candidate", canary_rollout_controller=controller,
        upstream_transport_fn=transport,
    )
    with TestClient(app) as client:
        assert client.post(CHAT, json=BODY).json()["replica"] == "http://candidate"
        failed = True
        assert client.post(CHAT, json=BODY).json()["replica"] == URLS["a"]
        assert client.post(CHAT, json=BODY).json()["replica"] == URLS["a"]
        assert client.get("/metrics").json()["canary_rollout_controller"]["current_stage"] == "rolled_back"


def test_cython_translates_fleet_proxy_gateway(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "fleet_proxy_gateway.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(gateway.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
