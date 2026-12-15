"""Per-request usage and ownership contracts for the in-process benchmark."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from models.inkling2_small.serving.async_decode_pipeline import make_batch_signature
from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.http_app import (
    LiveTPUv3Scheduler,
    build_v3_app,
    close_v3_app_resources,
)
from models.inkling2_small.serving.scheduler import (
    DualAsyncQueue,
    PackedDetokEntry,
    _ActiveDecode,
    _PendingRequest,
)
from models.inkling2_small.tests.test_http_app_stabilization_e2e import (
    Scheduler,
    Tokenizer,
)
from models.inkling2_small.tests.test_scheduler import (
    _CountingVocabTokenizer,
    _ScriptedEngine,
)


def _app(scheduler, *, batches=False, watch=False, **kwargs):
    return build_v3_app(
        scheduler, Tokenizer(), model_id="fixture", max_context=8192, own_runtime=False,
        enable_offline_batch_spooler=batches, enable_preemption_watcher=watch, **kwargs,
    )


def _terminal(cached):
    # Deliberately different from the provisional rendered prompt length.
    return {
        "done": True, "finish_reason": "stop", "prompt_tokens": 320,
        "cached_tokens": cached, "completion_tokens": 2,
    }


_CHAT = {"messages": [{"role": "user", "content": "ask " * 100}], "max_tokens": 8}


@pytest.mark.parametrize("marked", [False, True])
def test_messages_start_precedes_queue_read_and_final_usage_matches_json(marked):
    body = dict(_CHAT)
    if marked:
        body["system"] = [{
            "type": "text", "text": "shared preamble",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }]
    frames = []

    class StartFirstScheduler(Scheduler):
        def submit(self, tokens, **params):
            req_id, output = super().submit(tokens, **params)

            async def aget():
                # The first queue read must not happen until the client gets message_start.
                assert frames and frames[0]["type"] == "message_start"
                return output.get_nowait()

            return req_id, SimpleNamespace(aget=aget)

    scheduler = StartFirstScheduler(items=[{"content": "ok"}, _terminal(7)])
    app = _app(scheduler)

    async def stream():
        async def receive():
            return {"type": "http.request", "body": json.dumps({**body, "stream": True}).encode()}

        async def send(message):
            if message["type"] == "http.response.start":
                assert message["status"] == 200
            for line in message.get("body", b"").splitlines():
                if line.startswith(b"data: "):
                    frames.append(json.loads(line[6:]))

        await app({
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/v1/messages", "query_string": b"", "headers": [(b"content-type", b"application/json")],
        }, receive, send)

    try:
        asyncio.run(stream())
        assert frames[0]["message"]["usage"] == {
            "input_tokens": len(scheduler.submissions[0][0]), "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0, "output_tokens": 0,
        }
        assert [f["type"] for f in frames[-2:]] == ["message_delta", "message_stop"]
        usage = frames[-2]["usage"]
        assert usage["output_tokens"] == 2
        assert usage["cache_read_input_tokens"] == 7
        created = usage["cache_creation_input_tokens"]
        assert usage["input_tokens"] == 320 - 7 - created > 0
        if marked:
            assert created > 0
            assert usage["cache_creation"] == {
                "ephemeral_1h_input_tokens": created, "ephemeral_5m_input_tokens": 0,
            }
        else:
            assert created == 0 and "cache_creation" not in usage
        with TestClient(app) as client:
            response = client.post("/v1/messages", json=body)
            assert response.status_code == 200
            assert response.json()["usage"] == usage
    finally:
        close_v3_app_resources(app)


@pytest.mark.parametrize("stream", [False, True])
def test_chat_usage_counts_only_this_requests_matched_prefix(stream):
    scheduler = Scheduler()
    with TestClient(_app(scheduler)) as client:
        for cached, expected in [(11, 11), (0, 0), (-1, 0), (400, 320)]:
            scheduler.items = [{"content": "ok"}, _terminal(cached)]
            response = client.post("/v1/chat/completions", json={**_CHAT, "stream": stream})
            assert response.status_code == 200
            if stream:
                frames = [json.loads(line[6:]) for line in response.text.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                usage = frames[-1]["usage"]
            else:
                usage = response.json()["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == expected
            assert usage["prompt_tokens"] == 320 and usage["total_tokens"] == 322


def _done(output):
    terminal = None
    while (item := output.get(timeout=5)) is not None:
        assert "error" not in item, item
        if item.get("done"):
            terminal = item
    assert terminal is not None
    return terminal


@pytest.mark.parametrize("matches", [(1024,), (1024, 0)])
def test_paced_restore_replaces_staged_estimate_after_boundary_fallback(matches):
    gate = threading.Event()
    batched = []

    class GatedScheduler(LiveTPUv3Scheduler):
        def _run_loop(self):
            gate.wait()
            super()._run_loop()

    class RestoringEngine:
        max_slots = 4
        max_context = 8192

        def __init__(self):
            self.sessions = {}

        def begin_prefill(self, sid, prompt_tokens):
            session = SimpleNamespace(
                prefill_tokens=prompt_tokens, pending_tier2_hashes=(b"p0", b"p1"),
                prefill_pos=2048, restoring=True, token_ids=[],
            )
            self.sessions[sid] = session
            return session

        def prefill_one_chunk(self, sid, **kwargs):
            session = self.sessions[sid]
            if session.pending_tier2_hashes:
                if len(matches) == 1 and session.restoring:
                    session.restoring = False
                    return 1, None  # H2D progress is not a prefilled token.
                session.pending_tier2_hashes = ()
                session.prefill_pos = matches[session.prefill_tokens[0]]
            remaining = len(session.prefill_tokens) - session.prefill_pos
            chunk = min(512, remaining)
            session.prefill_pos += chunk
            return chunk, 1 if chunk == remaining else None

        def close_session(self, sid):
            self.sessions.pop(sid)

        def prefill_batched_chunks(self, sids, **kwargs):
            batched.append(len(sids))
            return [self.prefill_one_chunk(sid) for sid in sids]

    scheduler = GatedScheduler(RestoringEngine(), _CountingVocabTokenizer(), use_dspark=False)
    try:
        requests = [scheduler.submit([i] * 2080, max_tokens=1, temperature=0, top_p=1)
                    for i in range(len(matches))]
        gate.set()
        for (req_id, output), match in zip(requests, matches):
            terminal = _done(output)
            accounting = scheduler.pop_request_accounting(req_id)
            assert accounting is not None
            assert terminal["request_accounting"] == accounting
            assert terminal["cached_tokens"] == accounting["cached_tokens"] == match
            assert terminal["device_prefilled_tokens"] == accounting["device_prefilled_tokens"] == 2080 - match
            assert terminal["prompt_tokens"] == 2080
            assert terminal["completion_tokens"] == 1
            assert accounting["resumed"] is bool(match)
        assert batched[:1] == ([2] if len(matches) == 2 else [])
    finally:
        gate.set()
        scheduler.stop()


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_decode_keeps_matched_prefix_in_final_accounting(cancel):
    req = _PendingRequest("r", [1] * 10, 5, 0.0, 1.0, (), DualAsyncQueue(), None)
    act = _ActiveDecode(req, "s", 1, decoder=None, parser=None, cached_tokens=6, emitted_tokens=2)
    entry = PackedDetokEntry(act, (), cancelled=cancel, error_message=None if cancel else "decode failed")
    if cancel:
        req.cancelled.set()
    scheduler = LiveTPUv3Scheduler(_ScriptedEngine(), _CountingVocabTokenizer())
    try:
        scheduler._process_detok_entry(entry)
        snapshot = req.accounting_snapshot()
        assert snapshot["state"] == "terminal"
        assert snapshot["cached_tokens"] == 6 and snapshot["decoded_tokens"] == 2
        if not cancel:
            error = req.out_queue.get_nowait()
            assert error["cached_tokens"] == error["request_accounting"]["cached_tokens"] == 6
        assert req.out_queue.get_nowait() is None
    finally:
        scheduler.stop()


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("supported,prefer,dspark,expected", [
    (True, True, False, True),
    (True, False, False, None),
    (True, True, True, None),
    (False, True, False, None),
])
def test_true_plain_only_for_opted_in_compatible_engines(pipelined, supported, prefer, dspark, expected):
    # A short context forces the DSpark scheduler through its regular folded plain fallback.
    engine = _ScriptedEngine(max_context=6)
    observed = []

    def dispatch(sids, inputs, temperatures, top_ps, force):
        observed.append(force)
        if not pipelined:
            return [7]
        sig = make_batch_signature(
            mode="plain", session_ids=sids, temperatures=temperatures, top_ps=top_ps,
            shared_p=0, b_pad=1, pb=1,
        )
        return sig, np.array([7], dtype=np.int32), np.zeros((1, 13), dtype=np.int32)

    def modern(sids, inputs, *, temperatures, top_ps, force_true_plain=None):
        return dispatch(sids, inputs, temperatures, top_ps, force_true_plain)

    def legacy(sids, inputs, *, temperatures, top_ps):
        return dispatch(sids, inputs, temperatures, top_ps, None)

    if pipelined:
        engine.submit_plain_step = modern if supported else legacy
        engine.commit_plain_materialized = Mock()
        engine.submit_plain_step_from_meta = Mock()
        engine.submit_dspark_step = Mock()
        engine.submit_dspark_step_from_meta = Mock()
        engine.commit_dspark_materialized = Mock()
    else:
        engine.decode_step_plain = modern if supported else legacy
    scheduler = LiveTPUv3Scheduler(
        engine, _CountingVocabTokenizer(), use_dspark=dspark, prefer_true_plain=prefer,
    )
    try:
        _, output = scheduler.submit([1, 2], max_tokens=2, temperature=0, top_p=1)
        assert _done(output)["completion_tokens"] == 2
        assert observed == [expected]
    finally:
        scheduler.stop()


def _app_threads():
    return {t for t in threading.enumerate() if t.name in {"torad-tpu-gcp-preempt", "torad-tpu-hang-watchdog"}}


def test_disabled_cell_opens_no_spool_or_watcher_and_keeps_runtime(monkeypatch, tmp_path):
    monkeypatch.setenv("TORAD_TPU_BATCH_SPOOL_DIR", str(tmp_path))
    scheduler = Scheduler()
    scheduler.stop = Mock()
    storage = [Mock(), Mock(), Mock()]
    scheduler.engine._async_turn_parker, scheduler.engine._async_snapshotter, scheduler.engine.tiered_kv = storage
    watcher = SchedulerHangWatchdogV3(scheduler, enabled=False)
    watcher.stop = Mock()
    warmer = SimpleNamespace(status=lambda: {"stage": "complete"}, stop=Mock())
    canary = SimpleNamespace(
        is_idle_fn=lambda: False, enabled=False, healthy=True, status=dict, stop=Mock(),
    )
    probe = Mock(return_value=False)
    before = _app_threads()
    app = _app(scheduler, preemption_probe_fn=probe, hang_watchdog=watcher,
               background_warmer=warmer, numerical_canary=canary)
    with TestClient(app) as client:
        assert app.state.offline_batch_spooler is None
        assert app.state.batch_executor is None
        assert not (_app_threads() - before)
        for prefix in ("/v1/batches", "/v1/messages/batches"):
            assert client.post(prefix, json={}).status_code == 503
            assert client.get(prefix + "/x/results").status_code == 503
            assert client.post(prefix + "/x/cancel").status_code == 503
        assert client.get("/v1/messages/batches/x").status_code == 503
        assert client.get("/metrics").json()["offline_batches"] == {"enabled": False}
        health = client.get("/health").json()
        assert health["compilation_complete"] and not health["cache_publication_complete"]
    app.state.close_app_resources()
    close_v3_app_resources(app)
    assert not list(tmp_path.iterdir())
    probe.assert_not_called()
    for component in (scheduler, watcher, warmer, canary):
        component.stop.assert_not_called()
    for component in storage:
        component.close.assert_not_called()


def test_sequential_cells_release_spool_and_join_app_threads(monkeypatch, tmp_path):
    monkeypatch.setenv("TORAD_TPU_BATCH_SPOOL_DIR", str(tmp_path))
    scheduler = Scheduler()
    scheduler.engine.tiered_kv = Mock()
    before = _app_threads()
    # Reopening the same spool would fail with an exclusive lock left by any earlier cell.
    for lifespan in (False, True, False):
        probed = threading.Event()

        def probe(probed=probed):
            probed.set()
            return False

        app = _app(scheduler, batches=True, watch=True, preemption_probe_fn=probe)
        try:
            assert probed.wait(2)
            assert (tmp_path / ".spool.lock").exists()
            assert app.state.preemption_watcher._thread.is_alive()
            if lifespan:
                with TestClient(app):
                    executor = app.state.batch_executor
                    assert executor is not None and not executor.done()
                assert executor.done()
            else:
                app.state.close_app_resources()
            assert not (_app_threads() - before)
            assert app.state.offline_batch_spooler._lock_fd is None
            assert app.state.hang_watchdog._stop_ev.is_set()
            scheduler.engine.tiered_kv.close.assert_not_called()
        finally:
            close_v3_app_resources(app)


def test_warmup_compilation_does_not_imply_cache_publication():
    status = {"stage": "publishing", "compilation_complete": True, "cache_publication_complete": False}
    publication = {"pending": 1, "failed": 0}
    warmer = SimpleNamespace(status=Mock(return_value=status), publication_status=Mock(return_value=publication))
    with TestClient(_app(Scheduler(), background_warmer=warmer)) as client:
        health = client.get("/health").json()
        assert health["warmup_stage"] == "publishing"
        assert health["compilation_complete"] is True
        assert health["cache_publication_complete"] is False
        warmer.status.assert_called_once_with()
        warmer.publication_status.assert_not_called()
        metrics = client.get("/metrics").json()
        assert metrics["warmup"] == status
        assert metrics["compile_cache_publication"] == publication
        status.update(stage="complete", cache_publication_complete=True)
        assert client.get("/health").json()["cache_publication_complete"] is True
