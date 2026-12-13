"""Regression coverage for serving failure paths and queued work."""
from torad_tpu.scheduler.interface import SchedulerStatus
import json
import queue
import threading
from types import SimpleNamespace

import pytest

from torad_tpu.scheduler.loop import compute_v3_hbm_kv_budget
from torad_tpu.scheduler.interleave import choose_prefill_pass_indices


@pytest.mark.parametrize("skips,wait", [(8, 0.0), (0, 10.0)])
def test_cold_head_gets_a_slice_despite_warm_bursts(skips, wait):
    selected = choose_prefill_pass_indices(
        [250_000, 100, 200], has_active_decode=True, has_heavy_backlog=True,
        active_token_budget=512, backlog_token_budget=2048, idle_token_budget=2048,
        head_hol_skips=skips, head_wait_s=wait,
    )
    assert selected.indices == (0,)


def test_hbm_budget_never_recommends_fallback_over_measured_capacity():
    device = SimpleNamespace(memory_stats=lambda: {"bytes_limit": 12 * 1024**3, "bytes_in_use": 11 * 1024**3})
    budget = compute_v3_hbm_kv_budget([device], fallback_pages=1280)
    assert budget["recommended_pages"] == 1



def test_small_measured_hbm_capacity_preserves_unaligned_usable_pages():
    size = compute_v3_hbm_kv_budget([], max_slots=1, has_dspark=False, reserve_xla_gib=0)
    device = SimpleNamespace(memory_stats=lambda: {
        "bytes_limit": size["slot_state_bytes"] + size["bytes_per_page"] * 8,
        "bytes_in_use": 0,
    })
    measured = compute_v3_hbm_kv_budget([device], max_slots=1, has_dspark=False, reserve_xla_gib=0)
    assert measured["recommended_pages"] == 7


@pytest.fixture
def http_app(monkeypatch):
    from torad_tpu.api.app import build_v3_app

    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")
    state = SimpleNamespace(encodes=0, fail=None, items=None, clock=None, submitted=threading.Event())

    def encode(text, add_special_tokens=False):
        state.encodes += 1
        return SimpleNamespace(ids=[ord(c) + 1 for c in text])

    def submit(tokens, **kwargs):
        state.cancelled = kwargs["cancelled"]
        if state.fail:
            raise RuntimeError(state.fail)
        q = queue.Queue()
        items = state.items if state.items is not None else [
            {"content": "done"},
            {"done": True, "finish_reason": "stop", "prompt_tokens": len(tokens), "completion_tokens": 2},
        ]
        for item in items:
            q.put(item)
        q.put(None)
        state.submitted.set()
        return "req-test", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None),
        use_dspark=False, status=lambda: SchedulerStatus(alive=True), submit=submit,
    )
    state.scheduler = scheduler
    state.engine = scheduler.engine
    tokenizer = SimpleNamespace(get_vocab_size=lambda: 201_088, encode=encode)
    import time

    def clock():
        return time.monotonic() if state.clock is None else state.clock

    return build_v3_app(scheduler, tokenizer, model_id="test", max_context=8192,
                        enable_preemption_watcher=False, clock_fn=clock), state


def test_anthropic_stream_error_is_terminal(http_app):
    from fastapi.testclient import TestClient

    app, state = http_app
    state.items = [{"error": "decode failed"}]
    with TestClient(app) as client:
        result = client.post("/v1/messages", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True,
        })
    assert result.status_code == 200
    assert "event: error" in result.text
    assert "event: message_delta" not in result.text
    assert "event: message_stop" not in result.text


def test_anthropic_stream_reports_scheduler_stop_and_usage(http_app):
    from fastapi.testclient import TestClient

    app, state = http_app
    state.items = [
        {"content": "partial ST"},
        {"done": True, "finish_reason": "stop", "prompt_tokens": 9, "completion_tokens": 7,
         "stop_sequence": "STOP"},
    ]
    with TestClient(app) as client:
        result = client.post("/v1/messages", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True,
            "stop_sequences": ["STOP"],
        })
    frames = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
    terminal = next(frame for frame in frames if frame["type"] == "message_delta")
    assert terminal["delta"] == {"stop_reason": "stop_sequence", "stop_sequence": "STOP"}
    assert terminal["usage"]["output_tokens"] == 7
    assert "partial ST" in result.text


@pytest.mark.parametrize("path,payload", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/responses", {"input": "hi"}),
])
def test_openai_replay_skips_encoding_and_submission_failure_can_retry(http_app, path, payload):
    from fastapi.testclient import TestClient

    app, state = http_app
    headers = {"Idempotency-Key": "retry"}
    with TestClient(app, raise_server_exceptions=False) as client:
        state.fail = "temporarily unavailable"
        assert client.post(path, headers=headers, json=payload).status_code == 500
        state.fail = None
        assert client.post(path, headers=headers, json=payload).status_code == 200
        encodes = state.encodes
        replay = client.post(path, headers=headers, json=payload)
        assert replay.headers.get("X-Torad-Idempotency-Replayed") == "true"
        assert state.encodes == encodes


def test_responses_retrieval_does_not_return_private_conversation(http_app):
    from fastapi.testclient import TestClient

    app, _ = http_app
    with TestClient(app) as client:
        response = client.post("/v1/responses", json={"input": "private user prompt"})
        assert response.status_code == 200
        result = client.get("/v1/responses/" + response.json()["id"])
    assert result.status_code == 200
    assert "private user prompt" not in result.text


@pytest.mark.parametrize("path,payload", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/responses", {"input": "hi"}),
    ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
])
@pytest.mark.parametrize("decode_error", [False, True])
def test_streams_release_quota_and_idempotency_on_exit(http_app, path, payload, decode_error):
    from fastapi.testclient import TestClient

    app, state = http_app
    if decode_error:
        state.items = [{"error": "decode failed"}]
    with TestClient(app) as client:
        for _ in range(2):
            result = client.post(path, headers={"Idempotency-Key": "stream"}, json={**payload, "stream": True})
            assert result.status_code == 200, result.text
            assert app.state.rate_limiter.stats()["active_reservations"] == 0
        assert app.state.rate_limiter.stats()["reconciled"] == 2


@pytest.mark.parametrize("anthropic", [False, True])
@pytest.mark.parametrize("legacy_mock", [False, True])
def test_batch_submissions_publish_results(http_app, monkeypatch, anthropic, legacy_mock):
    from fastapi.testclient import TestClient

    app, _ = http_app
    recorded = threading.Event()
    spool = app.state.offline_batch_spooler
    method = "record_item_result" if legacy_mock else "record_dispatched_item_result"
    record_result = getattr(spool, method)

    def record(*args, **kwargs):
        if legacy_mock:
            assert "dispatch_generation" not in kwargs
        else:
            assert kwargs["dispatch_generation"] > 0
        result = record_result(*args, **kwargs)
        recorded.set()
        return result

    if legacy_mock:
        monkeypatch.setattr(spool, "record_dispatched_item_result", None)
    monkeypatch.setattr(spool, method, record)
    request_body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
    with TestClient(app) as client:
        if anthropic:
            path = "/v1/messages/batches"
            submit = client.post(path, json={"requests": [{"custom_id": "one", "params": request_body}]})
            id_key = "id"
        else:
            path = "/v1/batches"
            row = {"custom_id": "one", "method": "POST", "url": "/v1/chat/completions", "body": request_body}
            submit = client.post(path, json={"jsonl": json.dumps(row)})
            id_key = "batch_id"
        assert submit.status_code == 200, submit.text
        assert recorded.wait(5), "batch did not produce a result"
        response = client.get(f"{path}/{submit.json()[id_key]}/results")
        assert response.status_code == 200, response.text
        result = json.loads(response.text)
        assert result["custom_id"] == "one"
        if anthropic:
            assert result["result"]["message"]["content"] == [{"type": "text", "text": "done"}]
        else:
            assert result["response"]["body"]["choices"][0]["message"]["content"] == "done"


def test_legacy_metrics_collection_does_not_run_in_the_event_loop(http_app):
    import asyncio
    from fastapi.testclient import TestClient

    app, state = http_app

    def legacy_stats():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return {"enabled": True}

    # An older engine cannot accept flush=False. It still must not block SSE.
    state.engine.prefix_cache_stats = legacy_stats
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 200


def test_compaction_keeps_final_tool_result_with_its_call():
    from torad_tpu.config.context import fit_compaction_messages_to_budget

    old_user = {"role": "user", "content": "old"}
    old_assistant = {"role": "assistant", "content": "old"}
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu", "name": "lookup", "input": {}}]}
    result = {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu", "content": "answer"},
        {"type": "text", "text": "Your task is to create a detailed summary of this conversation"},
    ]}
    fit = fit_compaction_messages_to_budget(
        [old_user, old_assistant, use, result],
        encode_fn=lambda messages: [0] * sum(70 if msg in (old_user, old_assistant) else 5 for msg in messages),
        max_context=60,
    )
    assert fit.messages[-2:] == [use, result]
    roles = [msg["role"] for msg in fit.messages]
    assert all(a != "user" or b != "user" for a, b in zip(roles, roles[1:]))


def test_frozen_cli_finds_python_without_virtual_env():
    from torad_tpu.cli import _resolve_multiprocessing_python

    assert _resolve_multiprocessing_python(
        environ={}, sys_executable="/bin/torad-tpu-serve", is_frozen=True,
        which_fn=lambda name: "/usr/bin/python3" if name == "python3" else None,
    ) == "/usr/bin/python3"


def test_scheduler_admits_parked_warm_turn_with_heavy_lane_occupied():
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    gate = threading.Event()
    begin_order = []
    chunk_order = []

    class Engine:
        max_slots = 4
        max_context = 327_680
        sessions = {}
        prefix_cache = SimpleNamespace(
            _entries={}, estimate_parked_match_tokens=lambda tokens: 218_200 if tokens[0] == 20 else 0,
        )

        def begin_prefill(self, sid, tokens, *, tenant_id="default", precomputed_hashes=None, vision_spans=()):
            begin_order.append(tokens[0])
            sess = SimpleNamespace(
                prefill_tokens=tokens, prefill_pos=self.prefix_cache.estimate_parked_match_tokens(tokens),
                token_ids=[],
            )
            self.sessions[sid] = sess
            return sess

        def prefill_one_chunk(self, sid, *, max_chunk_tokens, **kwargs):
            sess = self.sessions[sid]
            chunk_order.append(sess.prefill_tokens[0])
            n = min(max_chunk_tokens, len(sess.prefill_tokens) - sess.prefill_pos)
            sess.prefill_pos += n
            return n, 9 if sess.prefill_pos == len(sess.prefill_tokens) else None

        def close_session(self, sid, *, commit_turn=True):
            self.sessions.pop(sid)

    class GatedScheduler(AsyncLiveTPUv3Scheduler):
        def _run_loop(self):
            gate.wait(5)
            super()._run_loop()

    tok = SimpleNamespace(get_vocab=lambda: {}, decode=lambda ids, **kwargs: "ok")
    sched = GatedScheduler(Engine(), tok, use_dspark=False)
    try:
        requests = [sched.submit(p, max_tokens=1, temperature=1, top_p=0.9)
                    for p in ([10] * 24_000, [20] * 220_000)]
        gate.set()
        for _, q in requests:
            while (item := q.get(timeout=5)) is not None:
                assert "error" not in item
        assert set(begin_order) == {10, 20}
        assert chunk_order[0] == 20
    finally:
        gate.set()
        sched.stop()



def test_disconnect_during_first_sse_frame_releases_request(http_app):
    import asyncio
    from starlette.requests import ClientDisconnect

    app, state = http_app
    body = json.dumps({"prompt": "hi", "stream": True}).encode()

    async def request():
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/v1/completions", "root_path": "", "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"idempotency-key", b"disconnected")],
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("peer closed")

        with pytest.raises(ClientDisconnect):
            await app(scope, receive, send)

    asyncio.run(request())
    assert state.cancelled.is_set()
    assert app.state.rate_limiter.stats()["active_reservations"] == 0


def test_pipeline_abort_waits_for_device_before_discarding_deferred_turn():
    from torad_tpu.engine.pipeline import (
        AsyncDecodePipelineController, make_batch_signature,
    )

    events = []
    pipeline = AsyncDecodePipelineController(
        close_session_fn=lambda sid, *, commit_turn: events.append((sid, commit_turn)),
    )
    sig = make_batch_signature(
        mode="plain", session_ids=["ending"], temperatures=[1.0], top_ps=[0.9],
        shared_p=0, b_pad=1, pb=1,
    )

    def wait_for_device(handle):
        events.append("device completed")
        return None, None

    pipeline.submit_initial(sig, None, None, object(), input_tokens=[0], materialize_fn=wait_for_device)
    assert pipeline.mark_finished_after_inflight("ending", commit_turn=True)
    pipeline.abort()
    assert not pipeline.has_in_flight
    assert events == ["device completed", ("ending", False)]


@pytest.mark.parametrize("stream", [False, True])
def test_response_continuations_are_scoped_to_the_creating_tenant(http_app, stream):
    from fastapi.testclient import TestClient

    app, _ = http_app
    owner = {"X-Tenant-ID": "owner"}
    other = {"X-Tenant-ID": "other"}
    with TestClient(app) as client:
        sent = client.post("/v1/responses", headers=owner, json={"input": "private", "stream": stream})
        assert sent.status_code == 200, sent.text
        if stream:
            events = [json.loads(row[6:]) for row in sent.text.splitlines() if row.startswith("data: ")]
            completed = next(event["response"] for event in events if event["type"] == "response.completed")
        else:
            completed = sent.json()
        response_id = completed["id"]
        detail = "/v1/responses/" + response_id
        assert client.get(detail, headers=owner).status_code == 200
        assert client.get(detail, headers=other).status_code == 404
        assert client.delete(detail, headers=other).status_code == 404
        followup = {"input": "next", "previous_response_id": response_id}
        assert client.post("/v1/responses", headers=other, json=followup).status_code == 404
        assert client.post("/v1/responses", headers=owner, json=followup).status_code == 200


@pytest.mark.parametrize("path,payload", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/responses", {"input": "hi"}),
    ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
])
def test_incomplete_nonstreaming_generation_can_retry_without_persisting(http_app, path, payload):
    from fastapi.testclient import TestClient

    app, state = http_app
    state.items = [{"content": "truncated"}]
    headers = {"Idempotency-Key": "truncated"}
    with TestClient(app) as client:
        assert client.post(path, headers=headers, json=payload).status_code == 503
        assert app.state.idempotency_registry.stats()["cached_entries"] == 0
        assert app.state.idempotency_registry.stats()["inflight_entries"] == 0
        assert app.state.responses_bridge.stats()["stored_total"] == 0
        assert app.state.rate_limiter.stats()["active_reservations"] == 0
        state.items = None
        assert client.post(path, headers=headers, json=payload).status_code == 200


def test_http_followers_wait_on_the_original_leader_lease(http_app, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient

    app, state = http_app
    follower_waiting = threading.Event()
    original_wait = app.state.idempotency_registry.wait_for_leader

    def wait_for_leader(lease):
        follower_waiting.set()
        return original_wait(lease, timeout_s=5)

    monkeypatch.setattr(app.state.idempotency_registry, "wait_for_leader", wait_for_leader)
    q = queue.Queue()

    def submit(tokens, **kwargs):
        state.submitted.set()
        return "leader", q

    state.scheduler.submit = submit
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        def send():
            return client.post("/v1/completions", headers={"Idempotency-Key": "shared"}, json={"prompt": "hi"})

        leader = pool.submit(send)
        try:
            assert state.submitted.wait(5)
            follower = pool.submit(send)
            assert follower_waiting.wait(5)
        finally:
            q.put({"done": True, "finish_reason": "stop", "prompt_tokens": 2, "completion_tokens": 1})
            q.put(None)
        leader_response = leader.result(5)
        follower_response = follower.result(5)
        assert leader_response.status_code == follower_response.status_code == 200
        assert leader_response.json() == follower_response.json()
        assert follower_response.headers["X-Torad-Idempotency-Replayed"] == "true"


def test_stream_cancels_and_reconciles_even_if_lease_cleanup_fails(http_app, monkeypatch):
    from fastapi.testclient import TestClient

    app, state = http_app

    def fail_abort(lease):
        raise RuntimeError("injected abort failure")

    monkeypatch.setattr(app.state.idempotency_registry, "abort_inflight", fail_abort)
    with TestClient(app) as client:
        result = client.post("/v1/completions", headers={"Idempotency-Key": "error"},
                             json={"prompt": "hello", "stream": True})
        assert result.status_code == 200
        assert state.cancelled.is_set()
        assert app.state.rate_limiter.stats()["active_reservations"] == 0
        assert app.state.activity_tracker.snapshot()[0] == 0


def test_batch_retries_result_persistence_without_reexecuting_or_charging_user_quota(http_app, monkeypatch):
    from fastapi.testclient import TestClient

    app, state = http_app
    spool = app.state.offline_batch_spooler
    record_done = threading.Event()
    record = spool.record_dispatched_item_result
    lease_ids = []

    def fail_once_then_record(batch_id, custom_id, *, dispatch_generation, **outcome):
        lease_ids.append(dispatch_generation)
        if len(lease_ids) == 1:
            raise OSError("temporary disk failure")
        result = record(batch_id, custom_id, dispatch_generation=dispatch_generation, **outcome)
        if result.completed_requests == 2:
            record_done.set()
        return result

    def reject_user_quota(*args, **kwargs):
        raise AssertionError("offline items must not reserve interactive quota")

    monkeypatch.setattr(spool, "record_dispatched_item_result", fail_once_then_record)
    monkeypatch.setattr(app.state.rate_limiter, "check_and_reserve", reject_user_quota)
    state.clock = app.state.activity_tracker._last_activity + 1.0
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    rows = [{"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": body} for i in range(2)]
    with TestClient(app) as client:
        response = client.post("/v1/batches", json={"jsonl": "\n".join(map(json.dumps, rows))})
        assert response.status_code == 200
        assert record_done.wait(5), "idle batch worker did not persist both results"
        assert len(lease_ids) == 3
        assert 0 < lease_ids[0] == lease_ids[1] < lease_ids[2]
        assert app.state.activity_tracker.snapshot() == (0, 1.0)


def test_pipeline_abort_closes_remaining_leases_after_close_failure():
    from torad_tpu.engine.pipeline import (
        AsyncDecodePipelineController, make_batch_signature,
    )

    closed = []

    def close(sid, *, commit_turn):
        assert not commit_turn
        if sid == "broken":
            raise RuntimeError("close failed")
        closed.append(sid)

    pipeline = AsyncDecodePipelineController(close_session_fn=close)
    sig = make_batch_signature(mode="plain", session_ids=["broken", "healthy"],
                               temperatures=[1.0] * 2, top_ps=[0.9] * 2, shared_p=0, b_pad=2, pb=1)
    pipeline.submit_initial(sig, [1, 2], None, object(), input_tokens=[0, 0])
    for sid in sig.session_ids:
        assert pipeline.mark_finished_after_inflight(sid, commit_turn=True)
    pipeline.abort()
    assert closed == ["healthy"]
    assert not pipeline.has_in_flight


@pytest.mark.parametrize("scenario", ["warm_behind_heavy", "cancel", "preempt"])
def test_scheduler_admits_after_capacity_changes(scenario):
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    gate = threading.Event()

    class GatedScheduler(AsyncLiveTPUv3Scheduler):
        def _run_loop(self):
            gate.wait(5)
            super()._run_loop()

    from tests.support.engines import NoPrefillReservations

    class AdmissionEngine(NoPrefillReservations):
        free_unpinned_page_count = 32
        max_slots = 2

        def __init__(self):
            self.opened = {}

        def begin_prefill(self, session_id, prompt_tokens, *, tenant_id, precomputed_hashes, vision_spans):
            self.opened[session_id] = prompt_tokens
            return SimpleNamespace(prefill_pos=0)

        def close_session(self, session_id, *, commit_turn):
            self.opened.pop(session_id)

    engine = AdmissionEngine()
    tokenizer = SimpleNamespace(get_vocab=lambda: {})
    sched = GatedScheduler(engine, tokenizer, use_dspark=False, max_batch_size=2)

    def submit(n, cancelled=None):
        return sched.submit([1] * n, max_tokens=1, temperature=1, top_p=0.9, cancelled=cancelled)

    try:
        if scenario == "warm_behind_heavy":
            submit(4096)
            sched._admit_pending()
            submit(4096)
            warm_id, _ = submit(5)
            sched._admit_pending()
        else:
            cancelled = threading.Event()
            if scenario == "cancel":
                submit(4096, cancelled)
            warm_id, _ = submit(5)
            sched._drain_inbox()
            sched._pending_admission_paused = True
            if scenario == "cancel":
                cancelled.set()
            else:
                sched._active = [SimpleNamespace(session_id=sid) for sid in ("victim", "running")]
                sched._preemptor.select_preemption_victim = lambda *args, **kwargs: sched._active[0]
                sched._preemptor.suspend_active_decode = lambda *args, **kwargs: None
            sched._admit_pending()
        assert warm_id in [job.req.req_id for job in sched._prefilling]
        assert [1] * 5 in engine.opened.values()
    finally:
        sched._active.clear()
        sched._stop_ev.set()
        gate.set()
        sched.stop()


@pytest.mark.parametrize("blocked", ["parker", "snapshotter", "mirror"])
def test_stalled_producer_bounds_shutdown_without_closing_storage_under_a_writer(blocked):
    from torad_tpu.engine.executor import LiveTPUv3Engine
    from torad_tpu.engine.sessions.shutdown import SessionShutdown

    release = threading.Event()
    reached = threading.Event()
    drained = threading.Event()
    stopped = []

    def component(name):
        def close():
            if name == blocked:
                reached.set()
                release.wait(3)
            stopped.append(name)
            if name == "storage":
                drained.set()
        return SimpleNamespace(close=close)

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine.session_shutdown = SessionShutdown(
        parker=component("parker"), snapshots=component("snapshotter"),
        mirror=component("mirror"), storage=component("storage"),
    )
    try:
        with pytest.raises(TimeoutError):
            engine.close(timeout=0.05)
        assert reached.wait(1)
        assert not drained.is_set()
    finally:
        release.set()
    assert drained.wait(1)
    engine.close()
    assert stopped == ["parker", "snapshotter", "mirror", "storage"]


def test_shutdown_surfaces_transfer_failure_after_releasing_storage():
    from torad_tpu.engine.sessions.shutdown import SessionShutdown

    storage_closed = threading.Event()

    def fail_transfer():
        raise RuntimeError("device transfer failed")

    shutdown = SessionShutdown(
        parker=None, snapshots=SimpleNamespace(close=fail_transfer), mirror=None,
        storage=SimpleNamespace(close=storage_closed.set),
    )
    with pytest.raises(RuntimeError, match="device transfer failed"):
        shutdown.close(timeout=1)
    assert storage_closed.is_set()


def test_lifespan_bounds_scheduler_join_and_still_closes_storage(http_app):
    from fastapi.testclient import TestClient

    from torad_tpu.engine.executor import LiveTPUv3Engine
    from torad_tpu.engine.sessions.shutdown import SessionShutdown

    app, state = http_app
    observed = []
    state.scheduler.stop = lambda timeout=None: observed.append(("scheduler", timeout))
    state.engine.close = lambda: LiveTPUv3Engine.close(state.engine)

    def component(name):
        return SimpleNamespace(close=lambda: observed.append(name))

    state.engine.session_shutdown = SessionShutdown(
        parker=component("parker"), snapshots=component("snapshotter"),
        mirror=component("mirror"), storage=component("storage"),
    )
    with TestClient(app):
        pass
    assert observed == [("scheduler", 30.0), "parker", "snapshotter", "mirror", "storage"]
