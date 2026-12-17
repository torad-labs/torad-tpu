"""Per-request cache usage as clients see it, and warmup status as operators see it."""

import json
import queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from tests.test_http_app_stabilization_e2e import Scheduler, make_app
from torad_tpu.scheduler.detokenizer import Detokenizer
from torad_tpu.scheduler.prefill import PrefillRow
from torad_tpu.scheduler.requests import (
    PackedDetokEntry,
    _ActiveDecode,
    _PendingRequest,
    _PrefillJob,
)
from torad_tpu.scheduler.stream import _AsyncOutQueue


def _terminal(cached):
    # Deliberately different from the provisional rendered prompt length.
    return {
        "done": True, "finish_reason": "stop", "prompt_tokens": 320,
        "cached_tokens": cached, "completion_tokens": 2,
    }


def _request(prompt_len, max_tokens=8):
    return _PendingRequest(
        req_id="r", prompt_tokens=[1] * prompt_len, max_tokens=max_tokens, temperature=0.0,
        top_p=1.0, stop_strings=(), out_queue=_AsyncOutQueue(), loop=None,
    )


def _sse(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]


_CHAT = {"messages": [{"role": "user", "content": "ask " * 100}], "max_tokens": 8}


@pytest.mark.parametrize("marked", [False, True])
def test_messages_stream_and_json_report_the_same_cache_usage(marked):
    body = dict(_CHAT)
    if marked:
        body["system"] = [{
            "type": "text", "text": "shared preamble",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }]
    scheduler = Scheduler(items=[{"content": "ok"}, _terminal(7)])
    with TestClient(make_app(scheduler)) as client:
        streamed = client.post("/v1/messages", json={**body, "stream": True})
        assert streamed.status_code == 200
        frames = _sse(streamed.text)
        start = frames[0]["message"]["usage"]
        assert start["output_tokens"] == 0
        assert {"input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"} <= set(start)
        if not marked:
            assert start == {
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
        response = client.post("/v1/messages", json=body)
        assert response.status_code == 200
        assert response.json()["usage"] == usage


@pytest.mark.parametrize("stream", [False, True])
def test_chat_usage_counts_only_this_requests_matched_prefix(stream):
    scheduler = Scheduler()
    with TestClient(make_app(scheduler)) as client:
        for cached, expected in [(11, 11), (0, 0), (-1, 0), (400, 320)]:
            scheduler.items = [{"content": "ok"}, _terminal(cached)]
            response = client.post("/v1/chat/completions", json={**_CHAT, "stream": stream})
            assert response.status_code == 200
            usage = _sse(response.text)[-1]["usage"] if stream else response.json()["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == expected
            assert usage["prompt_tokens"] == 320 and usage["total_tokens"] == 322


def test_paced_restore_counts_only_device_prefill_and_binds_the_restored_prefix():
    req = _request(2080, max_tokens=1)
    job = _PrefillJob(req, "s", cached_tokens=2048)  # The staged estimate, before the final bind.
    session = SimpleNamespace(pending_tier2_hashes=(b"p0", b"p1"), prefill_pos=0, last_snapshot_committed_page=0)
    engine = SimpleNamespace(sessions={"s": session})
    vtc = Mock()
    row = PrefillRow(job, restoring=True, snapshot_page=0)

    row.advance(engine, 1, 0.0, vtc)  # H2D progress is not a prefilled token.
    assert req.device_prefilled_tokens == 0 and job.cached_tokens == 2048
    vtc.charge_tokens.assert_not_called()

    # Only 1024 staged tokens had a compatible boundary; the next 512 were computed.
    session.pending_tier2_hashes = ()
    session.prefill_pos = 1024 + 512
    row.advance(engine, 512, 1.0, vtc)
    assert req.device_prefilled_tokens == 512
    assert job.cached_tokens == req.cached_tokens == 1024 and req.resumed
    vtc.charge_tokens.assert_called_once_with(req.vtc_key, hbm_cached=1024, cold_prefill=2080 - 1024)


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_decode_keeps_matched_prefix_in_final_accounting(cancel):
    req = _request(10, max_tokens=5)
    act = _ActiveDecode(
        req=req, session_id="s", next_input_token=1, decoder=None, parser=None,
        cached_tokens=6, emitted_tokens=2,
    )
    if cancel:
        req.cancelled.set()
    Detokenizer(
        _detok_queue=queue.SimpleQueue(), _stop_token_ids=frozenset(),
        _control_token_ids=frozenset(), _has_full_control_vocab=True,
    )._process_detok_entry(
        PackedDetokEntry(act, (), cancelled=cancel, error_message=None if cancel else "decode failed"),
    )
    snapshot = req.accounting_snapshot()
    assert snapshot["state"] == "terminal"
    assert snapshot["cached_tokens"] == 6 and snapshot["decoded_tokens"] == 2
    if not cancel:
        error = req.out_queue.get_nowait()
        assert error["cached_tokens"] == error["request_accounting"]["cached_tokens"] == 6
    assert req.out_queue.get_nowait() is None


def test_warmup_compilation_does_not_imply_cache_publication():
    status = {"stage": "publishing", "compilation_complete": True, "cache_publication_complete": False}
    publication = {"pending_keys_by_destination": {"gs://mirror": 1}, "last_publication_error": None}
    warmer = SimpleNamespace(status=Mock(return_value=status), publication_status=Mock(return_value=publication))
    with TestClient(make_app(background_warmer=warmer)) as client:
        health = client.get("/health").json()
        assert health["warmup_stage"] == "publishing"
        assert health["compilation_complete"] is True
        assert health["cache_publication_complete"] is False
        warmer.publication_status.assert_not_called()
        metrics = client.get("/metrics").json()
        assert metrics["warmup"] == status
        assert metrics["compile_cache_publication"] == publication
        status.update(stage="complete", cache_publication_complete=True)
        assert client.get("/health").json()["cache_publication_complete"] is True
