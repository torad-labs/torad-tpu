"""Exercise tool validation, overload framing, and telemetry through the HTTP app."""

import asyncio
import json
import logging

from fastapi.testclient import TestClient
import pytest

from torad_tpu.api import app as http_app
from torad_tpu.models.inkling2_small.chat import END_SAMPLING
from tests.test_http_app_stabilization_e2e import Scheduler, Tokenizer, make_app


CHAT = {"messages": [{"role": "user", "content": "test"}], "max_tokens": 16}
TOOL = {"name": "lookup", "parameters": {"type": "object"}}
APIS = [
    ("/v1/chat/completions", {**CHAT, "tools": [{"type": "function", "function": TOOL}]}),
    ("/v1/responses", {"input": "test", "tools": [{"type": "function", **TOOL}]}),
    ("/v1/messages", {**CHAT, "tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}]}),
]


def events(response):
    assert response.status_code == 200, response.text
    result = []
    for frame in response.text.split("\n\n"):
        data = next((line[6:] for line in frame.splitlines() if line.startswith("data: ")), None)
        if data is not None:
            event = next((line[7:] for line in frame.splitlines() if line.startswith("event: ")), None)
            result.append((event, json.loads(data) if data != "[DONE]" else data))
    return result


def tool_items(raw, finish_reason):
    call = {"index": 0, "id": "call_test", "type": "function",
            "function": {"name": "lookup", "arguments": ""}}
    # The parser streamed the original arguments, but its final record fell
    # back to a raw wrapper because it could not parse the tool invocation.
    completed = {**call, "_invalid_tool_json": True,
                 "function": {"name": "lookup", "arguments": raw}}
    return [
        {"tool_call_deltas": [call, {"index": 0, "function": {"arguments": raw}}]},
        {"tool_calls": [completed], "tool_call_deltas": []},
        {"done": True, "finish_reason": finish_reason, "prompt_tokens": 100,
         "completion_tokens": 16, "generated_tokens_before_eos": [65], "stopped_token_id": 1},
    ]


@pytest.mark.parametrize("path,body", APIS)
@pytest.mark.parametrize("raw,finish_reason", [
    ('{"x":1,}', "tool_calls"), ('{"x":', "tool_calls"), ('{"x":', "length"),
])
def test_stream_only_completes_tools_with_valid_object_arguments(path, body, raw, finish_reason):
    class EosTokenizer(Tokenizer):
        def get_vocab(self):
            return {END_SAMPLING: 1}

    app = http_app.build_v3_app(
        Scheduler(tool_items(raw, finish_reason)), EosTokenizer(), model_id="fixture",
        max_context=8192, enable_preemption_watcher=False,
    )
    with TestClient(app) as client:
        response = client.post(path, json={**body, "stream": True})
        stream = events(response)
        cached_entries = client.get("/metrics").json()["turn_token_cache"]["entries"]

    if raw.endswith("}"):
        # The healed arguments are committed as a tool turn and no error is emitted.
        assert cached_entries == 1
        assert not any(event == "error" for event, _ in stream), stream
    else:
        # Truncated or unparseable JSON never enters turn continuity.
        assert cached_entries <= 1
        if finish_reason == "length":
            if path.endswith("/responses"):
                assert stream[-1][0] == "response.incomplete"
                assert stream[-1][1]["response"]["incomplete_details"]["reason"] == "max_output_tokens"
            elif path.endswith("/messages"):
                assert stream[-2][1]["delta"]["stop_reason"] == "max_tokens"
                assert stream[-1][0] == "message_stop"
            else:
                assert stream[-2][1]["choices"][0]["finish_reason"] == "length"
                assert stream[-1][1] == "[DONE]"
        else:
            if path.endswith("/responses"):
                assert stream[-1][0] == "response.failed"
                assert stream[-1][1]["response"]["error"]["code"] == "invalid_tool_call"
            elif path.endswith("/messages"):
                assert stream[-1][0] == "error"
                assert stream[-1][1]["error"]["type"] == "api_error"
            else:
                assert stream[-1][1]["error"]["type"] == "api_error"
                assert stream[-1][1]["error"]["code"] == "invalid_tool_call"


@pytest.mark.parametrize("path,body", APIS)
@pytest.mark.parametrize("failure", [TimeoutError("deadline exceeded"), OSError("internal failure")])
def test_stream_exceptions_end_with_typed_error(path, body, failure, monkeypatch):
    original = http_app.aget_stream_item
    reads = 0

    async def read_once(queue, loop):
        nonlocal reads
        reads += 1
        if reads == 1:
            return await original(queue, loop)
        raise failure

    monkeypatch.setattr(http_app, "aget_stream_item", read_once)
    with TestClient(make_app(Scheduler([{"content": "The answer is"}]))) as client:
        stream = events(client.post(path, json={**body, "stream": True}))
    expected = "overloaded_error" if isinstance(failure, TimeoutError) else "api_error"
    if path.endswith("/responses"):
        assert stream[-1][0] == "response.failed"
        assert stream[-1][1]["response"]["error"]["code"] == expected
    elif path.endswith("/messages"):
        assert stream[-1][0] == "error"
        assert stream[-1][1]["error"]["type"] == expected
    else:
        assert stream[-1][1]["error"]["type"] == expected
    if path.endswith("/messages"):
        assert [event for event, _ in stream] == [
            "message_start", "content_block_start", "content_block_delta", "content_block_stop", "error",
        ]


def test_anthropic_postprocessing_failure_closes_open_thinking_block(monkeypatch):
    app = make_app(Scheduler([
        {"reasoning": "thinking"},
        {"done": True, "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 2},
    ]))

    def fail(*args, **kwargs):
        raise RuntimeError("could not sign")

    monkeypatch.setattr(app.state.thinking_signature_codec, "sign_thinking", fail)
    with TestClient(app) as client:
        stream = events(client.post("/v1/messages", json={**CHAT, "stream": True}))
    assert [event for event, _ in stream][-2:] == ["content_block_stop", "error"]


@pytest.mark.parametrize("headers", [{}, {"content-length": "1"}, {"content-length": "65"}])
def test_body_cap_rejects_oversize_as_soon_as_known(headers, monkeypatch):
    monkeypatch.setenv("TORAD_TPU_MAX_BODY_BYTES", "64")
    scheduler = Scheduler()
    app = make_app(scheduler)
    # A later app's settings must not relax this app's request limit.
    monkeypatch.setenv("TORAD_TPU_MAX_BODY_BYTES", "1024")
    sent = []
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        assert reads <= 2
        if reads == 1:
            return {"type": "http.request", "body": b"x" * 65, "more_body": True}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app({
        "type": "http", "method": "POST", "path": "/v1/messages", "root_path": "",
        "headers": [(key.encode(), value.encode()) for key, value in headers.items()],
        "query_string": b"", "scheme": "http",
    }, receive, send))
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["error"]["type"] == "invalid_request_error"
    assert reads == (0 if headers.get("content-length") == "65" else 2)
    assert not scheduler.submissions


@pytest.mark.parametrize("status", [503, 504])
def test_retry_after_on_scheduler_overload_and_deadline(status):
    scheduler = Scheduler([{"error": "scheduler unavailable", "http_status": status}])
    with TestClient(make_app(scheduler)) as client:
        response = client.post("/v1/chat/completions", json=CHAT)
    assert response.status_code == status
    assert response.headers["Retry-After"] == "1"


def test_background_submissions_and_single_structured_request_log(caplog, monkeypatch):
    monkeypatch.delenv("TORAD_TPU_REQUEST_LOG", raising=False)
    caplog.set_level(logging.INFO, logger="torad_tpu.requests")
    scheduler = Scheduler()
    app = make_app(scheduler)
    monkeypatch.setenv("TORAD_TPU_REQUEST_LOG", "0")
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={**CHAT, "stream": True},
                               headers={"x-qos-tier": "background", "x-tenant-id": "tenant"})
        assert response.status_code == 200
    with TestClient(make_app(scheduler)) as quiet:
        assert quiet.post("/v1/chat/completions", json=CHAT).status_code == 200
    assert [opts["background"] for _, opts in scheduler.submissions] == [True, False]
    [record] = [json.loads(r.message) for r in caplog.records if r.name == "torad_tpu.requests"]
    assert record == {
        "request_id": "request-1", "tenant_id": "tenant", "qos_tier": "background",
        "prompt_tokens": len(scheduler.submissions[0][0]), "cached_tokens": 0,
        "completion_tokens": 2, "ttft_ms": record["ttft_ms"], "decode_ms": record["decode_ms"],
        "e2e_ms": record["e2e_ms"], "finish_reason": "stop", "error": None,
    }
    assert record["e2e_ms"] >= record["ttft_ms"] >= 0
    assert record["decode_ms"] >= 0


def test_dspark_metrics_report_windowed_acceptance():
    scheduler = Scheduler()
    engine = scheduler.engine
    engine.dspark_steps = 0
    engine.dspark_accepted_total = 0
    with TestClient(make_app(scheduler)) as client:
        client.get("/metrics")  # baseline scrape establishes the delta origin
        engine.dspark_steps, engine.dspark_accepted_total = 100, 350
        client.get("/metrics")  # records the (100, 350) delta
        engine.dspark_steps, engine.dspark_accepted_total = 110, 390
        sample = client.get("/metrics").json()  # records the (10, 40) delta
        assert sample["window_dspark_avg_accepted"] == pytest.approx(390 / 110, abs=1e-3)
        assert sample["dspark_steps"] == 110
        assert sample["dspark_avg_accepted_per_step"] == round(390 / 110, 3)
