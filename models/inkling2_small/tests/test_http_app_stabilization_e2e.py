"""Exercise stabilization fixes at the FastAPI and ASGI boundaries."""

import asyncio
import json
import queue
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from models.inkling2_small.serving.http_app import build_v3_app


_CHAT = {"messages": [{"role": "user", "content": "test prompt"}], "max_tokens": 8}


class Scheduler:
    def __init__(self, items=None):
        self.engine = SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None, num_chips=4)
        self._active, self._prefilling, self._pending = {}, {}, []
        self._thread = SimpleNamespace(is_alive=lambda: True)
        self.use_dspark = False
        self.items = items
        self.submissions = []

    def submit(self, tokens, **params):
        self.submissions.append((tokens, params))
        items = self.items if self.items is not None else (
            {"content": "ok"}, {"done": True, "finish_reason": "stop",
                                "prompt_tokens": len(tokens), "completion_tokens": 2},
        )
        output = queue.Queue()
        for item in items:
            output.put(item)
        output.put(None)
        return f"request-{len(self.submissions)}", output


class Tokenizer:
    def token_to_id(self, token):
        return None

    def get_vocab(self):
        return {}

    def id_to_token(self, tid):
        return chr(tid) if 0 <= tid < 0x110000 else ""

    def get_vocab_size(self):
        return 201_088

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(char) for char in text])

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens)


def make_app(scheduler=None, **params):
    return build_v3_app(
        scheduler or Scheduler(), Tokenizer(), model_id="fixture", max_context=8192,
        enable_preemption_watcher=False, **params,
    )


@pytest.mark.parametrize("method, path", [
    ("GET", "/internal/warm-state/export"), ("POST", "/internal/warm-state/import"),
    ("POST", "/internal/traces/drain"),
])
def test_admin_routes_fail_closed_and_do_not_accept_the_inference_key(monkeypatch, method, path):
    monkeypatch.delenv("TORAD_TPU_INTERNAL_ADMIN_KEY", raising=False)
    with TestClient(make_app(api_key="public-fixture")) as client:
        assert client.request(method, path, headers={"x-api-key": "public-fixture"}).status_code == 403
    with TestClient(make_app(api_key="public-fixture", admin_api_key="admin-fixture")) as client:
        assert client.request(method, path, headers={"x-api-key": "public-fixture"}).status_code in (401, 403)


def test_nonascii_invalid_api_key_returns_401():
    with TestClient(make_app(api_key="valid-fixture")) as client:
        assert client.get("/v1/models", headers=[(b"x-api-key", b"\xe9")]).status_code == 401


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {**_CHAT, "thinking": True}),
    ("/v1/chat/completions", {**_CHAT, "max_tokens": "abc"}),
    ("/v1/chat/completions", {**_CHAT, "n": "2"}),
    ("/v1/chat/completions", {**_CHAT, "n": 0}),
    ("/v1/chat/completions", {**_CHAT, "n": 2, "stream": True}),
    ("/v1/chat/completions", {**_CHAT, "logit_bias": {"10000000": 2}}),
    ("/v1/messages", {"messages": [False]}),
    ("/v1/messages", {**_CHAT, "temperature": "bad"}),
    ("/v1/messages", {**_CHAT, "thinking": True}),
])
def test_invalid_inputs_never_reach_scheduler(path, body):
    scheduler = Scheduler()
    with TestClient(make_app(scheduler)) as client:
        response = client.post(path, json=body)
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "invalid_request_error"
    assert not scheduler.submissions


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", _CHAT), ("/v1/completions", {"prompt": "work", "max_tokens": 8}),
])
def test_eof_without_done_releases_idempotency_and_quota(monkeypatch, path, body):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    scheduler = Scheduler([{"content": "partial"}])
    app = make_app(scheduler)
    with TestClient(app) as client:
        for _ in range(2):
            assert client.post(path, json=body, headers={"Idempotency-Key": "retry"}).status_code == 503
        assert len(scheduler.submissions) == 2
        assert app.state.idempotency_registry.stats()["inflight_entries"] == 0
        assert not app.state.rate_limiter._reservations


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", _CHAT), ("/v1/completions", {"prompt": "work", "max_tokens": 8}),
])
def test_replays_and_conflicts_never_reserve_again(monkeypatch, path, body):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    scheduler = Scheduler()
    app = make_app(scheduler)
    with TestClient(app) as client:
        headers = {"Idempotency-Key": "once"}
        first = client.post(path, json=body, headers=headers)
        assert first.status_code == 200
        replay = client.post(path, json=body, headers=headers)
        assert replay.content == first.content and replay.headers["X-Torad-Idempotency-Replayed"] == "true"
        assert client.post(path, json={**body, "max_tokens": 9}, headers=headers).status_code == 422
        assert len(scheduler.submissions) == 1
        assert app.state.rate_limiter.stats()["reconciled"] == 1
        assert not app.state.rate_limiter._reservations


def test_forks_return_every_requested_choice_and_bill_physical_work():
    scheduler = Scheduler()
    with TestClient(make_app(scheduler)) as client:
        stochastic = client.post("/v1/chat/completions", json={**_CHAT, "n": 3, "temperature": 1})
        assert stochastic.status_code == 200, stochastic.text
        assert [c["index"] for c in stochastic.json()["choices"]] == [0, 1, 2]
        assert stochastic.json()["usage"]["completion_tokens"] == 6
        greedy = client.post("/v1/chat/completions", json={**_CHAT, "n": 3, "temperature": 0})
        assert greedy.status_code == 200
        assert len(greedy.json()["choices"]) == 3
        assert len(scheduler.submissions) == 4


def test_sse_error_is_the_last_anthropic_event():
    with TestClient(make_app(Scheduler([{"error": "failure"}]))) as client:
        response = client.post("/v1/messages", json={**_CHAT, "stream": True})
        assert response.status_code == 200
        assert [line for line in response.text.splitlines() if line.startswith("event: ")] == [
            "event: message_start", "event: error",
        ]


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", _CHAT), ("/v1/completions", {"prompt": "hi", "max_tokens": 8}),
    ("/v1/responses", {"input": "hi"}), ("/v1/messages", _CHAT),
])
def test_send_failure_before_first_sse_chunk_releases_all_request_ownership(monkeypatch, path, body):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    scheduler = Scheduler()
    app = make_app(scheduler)

    async def simulate():
        payload = json.dumps({**body, "stream": True}).encode("utf-8")
        request_sent = False
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"idempotency-key", b"once")],
        }

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": payload}
            await asyncio.Future()

        async def send(message):
            if message["type"] == "http.response.start":
                raise OSError("simulated disconnected transport")

        with pytest.raises(Exception):
            await app(scope, receive, send)

    asyncio.run(simulate())
    assert scheduler.submissions[0][1]["cancelled"].is_set()
    assert app.state.activity_tracker.snapshot()[0] == 0
    assert app.state.idempotency_registry.stats()["inflight_entries"] == 0
    assert not app.state.rate_limiter._reservations
    assert app.state.sse_coalescer_policy.stats()["active_streams"] == 0
    assert app.state.trace_recorder.stats()["spans_finished"] == 1


def test_expired_budget_and_advisory_headers(monkeypatch):
    scheduler = Scheduler()
    with TestClient(make_app(scheduler, admin_api_key="admin-fixture")) as client:
        early = client.post("/v1/chat/completions", json=_CHAT, headers={"X-Torad-Remaining-Budget-Ms": "0"})
        assert early.status_code == 504 and not scheduler.submissions
        response = client.post("/v1/chat/completions", json=_CHAT)
        assert response.status_code == 200
        assert "X-Torad-Context-Utilization" in response.headers and "x-trace-id" in response.headers
        drained = client.post("/internal/traces/drain", headers={"x-api-key": "admin-fixture"})
        assert drained.status_code == 200 and drained.json()["resourceSpans"]


def test_batch_lifespan_drains_openai_and_anthropic_and_records_errors(monkeypatch):
    committed = threading.Event()
    scheduler = Scheduler()
    app = make_app(scheduler, batch_poll_interval_s=0.01)
    spooler = app.state.offline_batch_spooler
    record_result = spooler.record_item_result

    def signal_after_commit(*args, **kwargs):
        summary = record_result(*args, **kwargs)
        counts = spooler.stats()
        if counts["completed_items"] + counts["failed_items"] == 3:
            committed.set()
        return summary

    monkeypatch.setattr(spooler, "record_item_result", signal_after_commit)
    with TestClient(app) as client:
        rows = [
            {"custom_id": card, "method": "POST", "url": "/v1/chat/completions", "body": body}
            for card, body in (("one", _CHAT), ("bad", {**_CHAT, "max_tokens": "invalid"}))
        ]
        original = client.post("/v1/batches", json={"jsonl": "\n".join(map(json.dumps, rows))})
        assert original.status_code == 200, original.text
        anth = client.post("/v1/messages/batches", json={"requests": [{"custom_id": "two", "params": _CHAT}]})
        assert anth.status_code == 200, anth.text
        assert committed.wait(3)

        openai_results = client.get(f"/v1/batches/{original.json()['batch_id']}/results")
        assert openai_results.status_code == 200
        good, bad = map(json.loads, openai_results.text.splitlines())
        assert good["response"]["body"]["choices"][0]["message"]["content"] == "ok"
        assert bad["custom_id"] == "bad" and bad["error"]["code"] == "batch_item_failed"

        batch_id = anth.json()["id"]
        assert client.get(f"/v1/messages/batches/{batch_id}").json()["processing_status"] == "ended"
        anth_results = client.get(f"/v1/messages/batches/{batch_id}/results")
        assert anth_results.status_code == 200
        result = json.loads(anth_results.text)["result"]
        assert result["type"] == "succeeded"
        assert result["message"]["content"] == [{"type": "text", "text": "ok"}]
    assert len(scheduler.submissions) == 2


def _event_payloads(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


def test_documents_are_counted_and_verified_citations_use_source_offsets():
    source = {
        "type": "document", "title": "Fixture", "citations": {"enabled": True},
        "source": {"type": "text", "media_type": "text/plain", "data": "A known quote and remainder."},
    }
    body = {**_CHAT, "messages": [{"role": "user", "content": [source]}]}
    scheduler = Scheduler([
        {"content": 'See <cite doc="0">known'},
        {"content": ' quote</cite>'},
        {"done": True, "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 4},
    ])
    with TestClient(make_app(scheduler)) as client:
        path = "/v1/messages/count_tokens"
        baseline = client.post(path, json=_CHAT).json()["input_tokens"]
        assert client.post(path, json=body).json()["input_tokens"] > baseline
        response = client.post("/v1/messages", json=body)
        assert response.status_code == 200, response.text
        block = response.json()["content"][-1]
        expected = {
            "type": "char_location", "document_index": 0, "document_title": "Fixture",
            "cited_text": "known quote", "start_char_index": 2, "end_char_index": 13,
        }
        assert block == {"type": "text", "text": "known quote", "citations": [expected]}
        streamed = client.post("/v1/messages", json={**body, "stream": True})
        citations = [frame["delta"]["citation"] for frame in _event_payloads(streamed)
                     if frame.get("delta", {}).get("type") == "citations_delta"]
        assert citations == [expected]
        pdf = {**source, "source": {"type": "base64", "media_type": "application/pdf", "data": "AA=="}}
        invalid = {**body, "messages": [{"role": "user", "content": [pdf]}]}
        assert client.post(path, json=invalid).status_code == 400
        assert client.post("/v1/messages", json=invalid).status_code == 400


def test_each_anthropic_thinking_signature_covers_its_own_block():
    scheduler = Scheduler([
        {"reasoning": "first"}, {"content": "answer"}, {"reasoning": "second"},
        {"done": True, "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 3},
    ])
    app = make_app(scheduler)
    with TestClient(app) as client:
        response = client.post("/v1/messages", json={**_CHAT, "stream": True})
    signatures = [
        (frame["index"], frame["delta"]["signature"]) for frame in _event_payloads(response)
        if frame.get("delta", {}).get("type") == "signature_delta"
    ]
    assert [index for index, _ in signatures] == [0, 2]
    for (index, signature), text in zip(signatures, ("first", "second"), strict=True):
        assert app.state.thinking_signature_codec.verify_thinking(
            text, signature, model_id="fixture", block_index=index,
        )


def test_responses_uses_schema_hint_honors_none_and_gets_original_response():
    scheduler = Scheduler([
        {"content": '{"value":42}', "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "fixture", "arguments": "{}"},
        }]},
        {"done": True, "finish_reason": "tool_calls", "prompt_tokens": 100, "completion_tokens": 4},
    ])
    body = {
        "input": "give a value", "text": {"format": {"type": "json_object"}},
        "tools": [{"type": "function", "name": "fixture"}], "tool_choice": "none",
    }
    with TestClient(make_app(scheduler)) as client:
        generated = client.post("/v1/responses", json=body)
        assert generated.status_code == 200, generated.text
        output = generated.json()
        assert [item["type"] for item in output["output"]] == ["message"]
        meta = client.get(f"/v1/responses/{output['id']}").json()
        assert meta["id"] == output["id"] and "output" not in meta
        assert "JSON" in Tokenizer().decode(scheduler.submissions[0][0])
        stream = client.post("/v1/responses", json={**body, "stream": True})
        assert '"type": "function_call"' not in stream.text


def test_legacy_pretokenized_echo_and_unicode_offsets_do_not_invent_probabilities():
    class OffsetTokenizer(Tokenizer):
        def encode(self, text, add_special_tokens=False):
            encoding = super().encode(text, add_special_tokens)
            encoding.offsets = [(offset, offset + 1) for offset in range(len(text))]
            return encoding

    app = build_v3_app(
        Scheduler(), OffsetTokenizer(), model_id="fixture", max_context=8192,
        enable_preemption_watcher=False,
    )
    with TestClient(app) as client:
        response = client.post("/v1/completions", json={"prompt": [ord("é")], "echo": True, "logprobs": 1})
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["text"] == "éok"
    assert choice["logprobs"]["tokens"] == ["é", "o", "k"]
    assert choice["logprobs"]["text_offset"] == [0, 1, 2]
    assert choice["logprobs"]["token_logprobs"] == [None, None, None]


def test_chat_stream_finishes_quota_and_coalescer_after_the_terminal_event(monkeypatch):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    scheduler = Scheduler([{"reasoning": "think"}, {"content": "answer"},
                           {"done": True, "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 2}])
    app = make_app(scheduler)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={**_CHAT, "stream": True})
    chunks = [payload["choices"][0]["delta"] for payload in _event_payloads(response)]
    assert chunks == [{"role": "assistant"}, {"reasoning_content": "think"}, {"content": "answer"}, {}]
    assert response.text.endswith("data: [DONE]\n\n")
    assert app.state.rate_limiter.stats()["reconciled"] == 1
    assert app.state.sse_coalescer_policy.stats()["active_streams"] == 0


def test_spot_evacuation_plan_is_admin_only_and_classifies_offline_work():
    body = {"candidates": [{
        "session_id": "job", "tenant_id": "test", "qos_tier": "background", "prompt_tokens": 16,
        "page_hashes": [], "estimated_remaining_decode_ms": 50, "is_offline_batch": True,
    }]}
    with TestClient(make_app(api_key="public", admin_api_key="admin")) as client:
        path = "/internal/spot/evacuation-plan"
        assert client.post(path, json=body, headers={"x-api-key": "public"}).status_code == 401
        plan = client.post(path, json=body, headers={"x-api-key": "admin"})
        assert plan.status_code == 200, plan.text
        assert plan.json()["abort_immediately_session_ids"] == ["job"]


@pytest.mark.parametrize("stream", [False, True])
def test_responses_records_can_only_be_read_deleted_or_chained_by_owner(stream):
    with TestClient(make_app()) as client:
        owner = {"x-tenant-id": "tenant-a"}
        other = {"x-tenant-id": "tenant-b"}
        created = client.post("/v1/responses", json={"input": "private fixture", "stream": stream}, headers=owner)
        assert created.status_code == 200
        saved = (
            next(frame["response"] for frame in _event_payloads(created) if frame["type"] == "response.completed")
            if stream else created.json()
        )
        response_id = saved["id"]
        path = f"/v1/responses/{response_id}"
        followup = {"input": "continue", "previous_response_id": response_id}
        assert client.get(path, headers=other).status_code == 404
        assert client.delete(path, headers=other).status_code == 404
        assert client.post("/v1/responses", json=followup, headers=other).status_code == 404
        meta = client.get(path, headers=owner).json()
        assert meta["id"] == response_id and "output" not in meta
        assert client.post("/v1/responses", json=followup, headers=owner).status_code == 200
        assert client.delete(path, headers=owner).status_code == 200


@pytest.mark.parametrize("stream", [False, True])
def test_deadline_viability_checks_expired_at_ingress_and_prefill_cost_after_cache_lookup(stream):
    from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler

    closed_sessions = []

    class PostLookupEngine:
        devices = []
        max_slots = 4
        global_kv_pages = 1280
        free_page_count = 1280
        dspark_weights = None
        num_chips = 4
        prefix_cache = None  # Even before async parker publishes into prefix_cache!
        warm_hit = False

        def begin_prefill(self, session_id, prompt_tokens, tenant_id="default"):
            cached = max(0, len(prompt_tokens) - 4) if self.warm_hit else 0
            return SimpleNamespace(slot_id=0, prefill_pos=cached, prefill_tokens=list(prompt_tokens))

        def prefill_one_chunk(self, session_id, max_chunk_tokens=None, **kwargs):
            return True, ord("x")

        def close_session(self, session_id, commit_turn=False):
            closed_sessions.append((session_id, commit_turn))

    eng = PostLookupEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, Tokenizer(), use_dspark=False)
    long_prompt = "a" * 3_200
    try:
        with TestClient(make_app(sched)) as client:
            # 1) Expired budget fails immediately at HTTP ingress before scheduler admission.
            expired = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "stream": stream},
                headers={"X-Torad-Remaining-Budget-Ms": "0"},
            )
            assert expired.status_code == 504
            assert closed_sessions == []

            # 2) Cold miss after begin_prefill cache lookup -> HTTP 504 BEFORE SSE headers (both stream=False and True).
            eng.warm_hit = False
            cold = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 1, "stream": stream},
                headers={"X-Torad-Remaining-Budget-Ms": "20"},
            )
            assert cold.status_code == 504
            assert cold.json()["error"]["code"] == "insufficient_budget_for_prefill"
            assert len(closed_sessions) == 1 and closed_sessions[0][1] is False

            # 3) Matching turn resolved inside begin_prefill (e.g. after _async_turn_parker wait) -> 200 OK!
            eng.warm_hit = True
            warm = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 1, "stream": stream},
                headers={"X-Torad-Remaining-Budget-Ms": "20"},
            )
            assert warm.status_code == 200, warm.text
    finally:
        sched.stop()


@pytest.mark.anyio
async def test_stream_admission_cancels_on_disconnect_and_tolerates_closed_loop(monkeypatch):
    from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler

    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    block_first = threading.Event()
    release_first = threading.Event()
    started_sids = []

    class BlockingSlotEngine:
        devices = []
        max_slots = 1
        global_kv_pages = 1280
        free_page_count = 1280
        dspark_weights = None
        num_chips = 4
        prefix_cache = None

        def begin_prefill(self, session_id, prompt_tokens, tenant_id="default"):
            started_sids.append(session_id)
            if len(started_sids) == 1:
                block_first.set()
            return SimpleNamespace(slot_id=0, prefill_pos=0, prefill_tokens=list(prompt_tokens))

        def prefill_one_chunk(self, session_id, max_chunk_tokens=None, **kwargs):
            release_first.wait(timeout=3.0)
            return True, ord("x")

        def close_session(self, session_id, commit_turn=False):
            pass

    sched = AsyncLiveTPUv3Scheduler(BlockingSlotEngine(), Tokenizer(), use_dspark=False, max_batch_size=1)
    app = make_app(sched)
    try:
        # Occupy the single batch slot so the second request waits in scheduler._pending.
        _, first_q = sched.submit([97], max_tokens=1, temperature=0.0, top_p=1.0)
        assert await asyncio.to_thread(block_first.wait, 3.0)

        payload = json.dumps({"messages": [{"role": "user", "content": "queued"}], "max_tokens": 1, "stream": True}).encode()
        sent_body = False
        disconnect_now = asyncio.Event()
        responses = []

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await disconnect_now.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            responses.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"x-torad-remaining-budget-ms", b"5000"),
            ],
        }
        req_task = asyncio.create_task(app(scope, receive, send))
        await asyncio.sleep(0.05)
        assert not req_task.done(), "Connected client waiting >10ms for admission must not fail early"
        disconnect_now.set()
        await asyncio.wait_for(req_task, timeout=2.0)
        assert responses[0]["status"] == 499

        # Now queue a connected streaming client that waits >30ms for the slot to free up -> HTTP 200.
        sent_body_ok = False
        done_ok = asyncio.Event()
        responses_ok = []

        async def receive_ok():
            nonlocal sent_body_ok
            if not sent_body_ok:
                sent_body_ok = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await done_ok.wait()
            return {"type": "http.disconnect"}

        async def send_ok(msg):
            responses_ok.append(msg)
            if msg.get("type") == "http.response.body" and not msg.get("more_body", False):
                done_ok.set()

        scope_ok = {**scope, "state": {}}
        ok_task = asyncio.create_task(app(scope_ok, receive_ok, send_ok))
        await asyncio.sleep(0.035)
        assert not ok_task.done()
        # Release the first slot: the disconnected request must have been pruned, while ok_task succeeds (200).
        release_first.set()
        await asyncio.wait_for(ok_task, timeout=2.0)
        assert responses_ok[0]["status"] == 200
        assert len(started_sids) == 2
        assert not app.state.rate_limiter._reservations
    finally:
        release_first.set()
        sched.stop()

    # Closed loop during scheduler shutdown drain must not raise RuntimeError.
    closed_loop = asyncio.new_event_loop()
    closed_fut = closed_loop.create_future()
    closed_loop.close()
    sched2 = AsyncLiveTPUv3Scheduler(BlockingSlotEngine(), Tokenizer(), use_dspark=False, max_batch_size=1)

    def throwing_closed_loop_cb(_uncached):
        closed_loop.call_soon_threadsafe(closed_fut.set_result, None)
        return None

    sched2._pending.append(
        SimpleNamespace(
            tenant_id="default",
            background=False,
            prefill_viability_check=throwing_closed_loop_cb,
            out_queue=SimpleNamespace(put=lambda _v: None),
        )
    )
    _, q2 = sched2.submit([2], max_tokens=1, temperature=0.0, top_p=1.0, loop=asyncio.get_running_loop())
    sched2.stop()
    assert q2.get(timeout=1.0) is None


class _NeverFinishes(Scheduler):
    def submit(self, tokens, **params):
        self.submissions.append((tokens, params))

        class Waiting:
            async def aget(self):
                await asyncio.Future()

        return f"request-{len(self.submissions)}", Waiting()


@pytest.mark.anyio
@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", _CHAT),
    ("/v1/completions", {"prompt": "work", "max_tokens": 8}),
    ("/v1/responses", {"input": "work", "max_output_tokens": 8}),
    ("/v1/messages", {"model": "fixture", "messages": [{"role": "user", "content": "work"}], "max_tokens": 8}),
])
async def test_whole_body_requests_stop_generating_when_the_client_disconnects(monkeypatch, path, body):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    scheduler = _NeverFinishes()
    app = make_app(scheduler)
    payload = json.dumps(body).encode()
    sent = False
    gone = asyncio.Event()
    responses = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        responses.append(msg)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"idempotency-key", b"left")],
        "state": {},
    }
    task = asyncio.create_task(app(scope, receive, send))
    for _ in range(400):
        if scheduler.submissions:
            break
        await asyncio.sleep(0.005)
    assert scheduler.submissions and not task.done()
    gone.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert responses[0]["status"] == 499
    assert scheduler.submissions[0][1]["cancelled"].is_set()
    assert not app.state.rate_limiter._reservations
    assert app.state.idempotency_registry.stats()["inflight_entries"] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_responses_rate_limits_are_reserved_and_settled(monkeypatch, stream):
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    app = make_app()
    with TestClient(app) as client:
        response = client.post("/v1/responses", json={"input": "hi", "stream": stream})
        assert response.status_code == 200
        assert "x-ratelimit-remaining-tokens" in response.headers
        assert app.state.rate_limiter.stats()["reconciled"] == 1
        assert not app.state.rate_limiter._reservations


def _batch_row(custom_id="recover"):
    return json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": _CHAT})


def test_batch_shutdown_leaves_incomplete_work_for_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("TORAD_TPU_BATCH_SPOOL_DIR", str(tmp_path))
    submitted = threading.Event()

    class WaitingOutput:
        async def aget(self):
            await asyncio.Future()

    class InterruptedScheduler(Scheduler):
        def submit(self, tokens, **params):
            self.submissions.append((tokens, params))
            submitted.set()
            return "interrupted", WaitingOutput()

    original = make_app(InterruptedScheduler(), batch_poll_interval_s=0.01)
    with TestClient(original) as client:
        created = client.post("/v1/batches", json={"jsonl": _batch_row()})
        assert created.status_code == 200
        assert submitted.wait(3)
    assert original.state.offline_batch_spooler.stats()["failed_items"] == 0

    finished = threading.Event()
    recovered = make_app(batch_poll_interval_s=0.01)
    spooler = recovered.state.offline_batch_spooler
    assert spooler.stats()["queued_items"] == 1
    record = spooler.record_item_result

    def notify_after_commit(*args, **kwargs):
        result = record(*args, **kwargs)
        finished.set()
        return result

    monkeypatch.setattr(spooler, "record_item_result", notify_after_commit)
    with TestClient(recovered) as client:
        assert finished.wait(3)
        result = client.get(f"/v1/batches/{created.json()['batch_id']}/results")
        row = json.loads(result.text)
        assert row["custom_id"] == "recover" and row["response"]["status_code"] == 200


def test_batch_lease_uses_real_quiet_age_and_hbm_headroom(monkeypatch):
    used_facts = []
    observed = threading.Event()
    scheduler = Scheduler()
    scheduler.engine._free_pages = set(range(100))
    app = make_app(scheduler, batch_poll_interval_s=0.01, clock_fn=lambda: 100.0)
    spooler = app.state.offline_batch_spooler
    lease = spooler.pop_dispatchable_items

    def observe(**facts):
        if not observed.is_set():
            used_facts.append(facts)
            observed.set()
        return lease(**facts)

    monkeypatch.setattr(spooler, "pop_dispatchable_items", observe)
    with TestClient(app) as client:
        assert client.post("/v1/batches", json={"jsonl": _batch_row()}).status_code == 200
        assert observed.wait(3)
        assert used_facts[0]["last_interactive_completed_age_s"] == 0.0
        assert used_facts[0]["free_hbm_ratio"] == 100 / scheduler.engine.global_kv_pages
        assert scheduler.submissions == []


@pytest.mark.parametrize("method,path,body", [
    ("POST", "/v1/batches", {"jsonl": _batch_row()}),
    ("POST", "/v1/batches/example/cancel", None),
    ("GET", "/v1/batches/example/results", None),
    ("POST", "/v1/messages/batches", {"requests": [{"custom_id": "one", "params": _CHAT}]}),
    ("GET", "/v1/messages/batches/example", None),
    ("POST", "/v1/messages/batches/example/cancel", None),
    ("GET", "/v1/messages/batches/example/results", None),
])
def test_closed_batch_store_returns_service_unavailable(method, path, body):
    app = make_app()
    app.state.offline_batch_spooler.close()
    response = TestClient(app, raise_server_exceptions=False).request(method, path, json=body)
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "overloaded_error"


@pytest.mark.parametrize("path", [
    "/internal/kv-directory/ingest", "/internal/kv-handoff/negotiate", "/internal/kv-handoff/import",
])
def test_kv_mutations_require_separate_admin_auth(path):
    with TestClient(make_app(api_key="inference")) as client:
        assert client.post(path, json={}, headers={"x-api-key": "inference"}).status_code == 403
    with TestClient(make_app(api_key="inference", admin_api_key="operator")) as client:
        assert client.post(path, json={}, headers={"x-api-key": "inference"}).status_code == 401


def test_kv_directory_ranks_digests_on_injected_clock():
    from models.inkling2_small.serving.multi_replica_kv_directory import ReplicaKVDigestV3

    key = "ab" * 16
    digest = ReplicaKVDigestV3.from_page_hashes("fixture-donor", [key], created_at=100.0)
    headers = {"x-api-key": "operator"}
    with TestClient(make_app(admin_api_key="operator", clock_fn=lambda: 100.0)) as client:
        assert client.post("/internal/kv-directory/ingest", json=digest.to_dict(), headers=headers).json()["accepted"]
        path = "/internal/kv-directory/rank"
        assert client.post(path, json={"page_hashes": [key]}).status_code == 401
        ranked = client.post(path, json={"page_hashes": [key]}, headers=headers)
        assert ranked.status_code == 200
        assert ranked.json()["candidates"][0]["replica_id"] == "fixture-donor"


def test_forks_only_start_when_live_slots_and_pages_fit_and_pass_distinct_seeds():
    scheduler = Scheduler()
    scheduler.engine._sessions = {slot: object() for slot in range(7)}
    scheduler.engine._free_pages = set(range(50))
    request = {**_CHAT, "temperature": 0.8, "n": 2, "seed": 23}
    with TestClient(make_app(scheduler)) as client:
        assert client.post("/v1/chat/completions", json=request).status_code == 503
        scheduler.engine._sessions.clear()
        scheduler.engine._free_pages.clear()
        assert client.post("/v1/chat/completions", json=request).status_code == 503
        assert scheduler.submissions == []
        scheduler.engine._free_pages.update(range(50))
        assert client.post("/v1/chat/completions", json=request).status_code == 200
    assert len({params["seed"] for _, params in scheduler.submissions}) == 2


def test_scheduler_receives_supported_sampling_modifiers_and_compiled_bias():
    scheduler = Scheduler()
    with TestClient(make_app(scheduler)) as client:
        response = client.post("/v1/chat/completions", json={**_CHAT, "top_k": 12, "logit_bias": {"3": -2}})
        assert response.status_code == 200, response.text
        assert "logit_bias_compiler" in client.get("/metrics").json()
    settings = scheduler.submissions[0][1]
    assert settings["parsed_sampling"].top_k == 12
    assert settings["logit_bias_plan"] is not None


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_respects_deadline_and_exposes_compaction_advisory(stream):
    scheduler = Scheduler()
    with TestClient(make_app(scheduler)) as client:
        body = {**_CHAT, "stream": stream}
        expired = client.post("/v1/messages", json=body, headers={"X-Request-Timeout-S": "0"})
        assert expired.status_code == 504
        assert not scheduler.submissions
        response = client.post("/v1/messages", json=body)
        assert response.status_code == 200
        assert "x-torad-context-utilization" in response.headers


def test_shadow_canary_uses_live_verdict_without_changing_read_only_auth():
    from models.inkling2_small.serving.canary_shadow_gate import CanaryShadowGateV3

    gate = CanaryShadowGateV3()
    with TestClient(make_app(api_key="inference", admin_api_key="operator", canary_gate=gate)) as client:
        assert client.get("/health").status_code == 200
        gate.record_probe_results(total_probes=2, passed_probes=1)
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["canary_gate"]["stage"] == "rolled_back"
        status = client.get("/internal/canary/status", headers={"x-api-key": "inference"})
        assert status.status_code == 200
        assert status.json() == client.get("/metrics", headers={"x-api-key": "inference"}).json()["canary_gate"]
        assert client.get("/metrics").status_code == 401


@pytest.mark.parametrize("settings", [{"top_k": 4}, {"logit_bias": {"3": -2}}])
def test_scheduler_without_sampling_support_rejects_modifiers_instead_of_ignoring_them(settings):
    class BaseSamplingScheduler(Scheduler):
        def submit(self, tokens, *, max_tokens, temperature, top_p, stop_strings, loop, cancelled, tenant_id):
            return super().submit(tokens, max_tokens=max_tokens)

    scheduler = BaseSamplingScheduler()
    with TestClient(make_app(scheduler)) as client:
        response = client.post("/v1/chat/completions", json={**_CHAT, **settings})
        assert response.status_code == 400
        assert "does not support" in response.json()["error"]["message"]
        assert not scheduler.submissions
        assert client.post("/v1/chat/completions", json=_CHAT).status_code == 200
