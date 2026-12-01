"""Exercise both batch wire formats against the scheduler's real durable spool."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import anthropic_message_batches_bridge as batches
from models.inkling2_small.serving.offline_batch_idle_filler import (
    OfflineBatchIdleSpoolerV3,
    compute_batch_prefix_group_key,
)


IDLE = dict(active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=2, free_slots=8, free_hbm_ratio=1)


def _request(custom_id, **params):
    return {"custom_id": custom_id, "params": {
        "model": "local-model", "max_tokens": 128,
        "messages": [{"role": "user", "content": "one task"}],
        **params,
    }}


def _native(custom_id, body, *, batch_id, spool):
    return spool.submit_jsonl_batch(json.dumps({
        "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body,
    }), batch_id=batch_id)


def _completion(custom_id, *, message=None, finish="stop", **extras):
    return {
        "id": f"msg_{custom_id}", "model": "local-model", "choices": [
            {"message": {"role": "assistant", "content": "done"} if message is None else message,
             "finish_reason": finish, **extras},
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }


def _results(adapter, batch_id):
    raw = adapter.export_message_batch_results_jsonl(batch_id)
    assert not raw or raw.endswith("\n")
    return [json.loads(line) for line in raw.split("\n") if line]


def test_normalized_requests_share_native_prefix_groups_and_idle_admission():
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    system = [{"type": "text", "text": "shared"}, {"type": "text", "text": "prefix"}]
    schema = {"type": "object", "properties": {"file": {"type": "string"}}}
    native_messages = [{"role": "system", "content": "shared\nprefix"}]
    native_tools = [{"type": "function", "function": {"name": "read", "description": "", "parameters": schema}}]
    native_body = {"model": "local-model", "messages": [*native_messages, {"role": "user", "content": "native"}],
                   "tools": native_tools}
    try:
        status = adapter.submit_message_batch({"requests": [_request(
            "converted", system=system, tools=[{"name": "read", "input_schema": schema}],
            thinking={"type": "enabled", "budget_tokens": 4096},
            temperature=0.4, top_p=0.8, stop_sequences=["</done>"],
            messages=[
                {"role": "user", "content": "inspect"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "choose store"}, {"type": "text", "text": "reading"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"file": "résumé"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True, "content": [
                        {"type": "text", "text": "absent"}, {"type": "text", "text": "unchanged"},
                    ]},
                    {"type": "text", "text": "continue"},
                ]},
            ],
        )]})
        assert status["id"].startswith("msgbatch_")
        assert status["type"] == "message_batch" and status["processing_status"] == "in_progress"
        assert status["request_counts"] == {"processing": 1, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
        assert status["created_at"].endswith("Z") and status["ended_at"] is None

        _native("native", native_body, batch_id="native", spool=spool)
        assert spool.pop_dispatchable_items(**{**IDLE, "active_interactive_count": 1}) == ()
        rows = {item.custom_id: item for _, item in spool.pop_dispatchable_items(**IDLE)}
        assert rows["converted"].prefix_group_key == rows["native"].prefix_group_key
        assert rows["converted"].prefix_group_key == compute_batch_prefix_group_key(native_body)
        body = rows["converted"].body
        assert body["tools"] == native_tools
        assert body["reasoning_effort"] == "medium"
        assert body["temperature"] == 0.4 and body["top_p"] == 0.8
        assert body["stop"] == ["</done>"] and body["stream"] is False and body["max_tokens"] == 128
        messages = body["messages"]
        assert messages[0] == native_messages[0] and messages[1] == {"role": "user", "content": "inspect"}
        assert messages[2]["reasoning_content"] == "choose store" and messages[2]["content"] == "reading"
        call, = messages[2]["tool_calls"]
        assert call["id"] == "toolu_1"
        assert json.loads(call["function"]["arguments"]) == {"file": "résumé"}
        assert messages[3] == {
            "role": "tool", "tool_call_id": "toolu_1", "content": "absent\nunchanged", "is_error": True,
        }
        assert messages[4] == {"role": "user", "content": "continue"}
    finally:
        spool.close()


def test_results_are_durable_and_canceled_items_appear_in_original_order(tmp_path):
    clock = [100.0]
    spool = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=lambda: clock[0])
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool, wall_clock=lambda: 1_700_000_000)
    submitted = adapter.submit_message_batch({"requests": [_request(cid) for cid in ("left", "ok", "failed", "right")]},
                                             batch_id="explicit-batch-id")
    try:
        assert submitted["created_at"] == "2023-11-14T22:13:20Z"
        spool.pop_dispatchable_items(**IDLE)
        spool.record_item_result("explicit-batch-id", "ok", response_body=_completion("ok", message={
            "role": "assistant", "reasoning_content": "thinking through result", "content": "third line",
            "tool_calls": [{"id": "toolu_result", "function": {"name": "read", "arguments": '{"k":1}'}}],
        }, finish="tool_calls"))
        spool.record_item_result("explicit-batch-id", "failed", error="upstream failure")
        assert [row["custom_id"] for row in _results(adapter, "explicit-batch-id")] == ["ok", "failed"]
        clock[0] += 6
        status = adapter.cancel_message_batch("explicit-batch-id")
        assert status["processing_status"] == "ended"
        assert status["ended_at"] == "2023-11-14T22:13:26Z"
        assert status["results_url"] == "/v1/messages/batches/explicit-batch-id/results"
        assert status["request_counts"] == {"processing": 0, "succeeded": 1, "errored": 1, "canceled": 2, "expired": 0}
    finally:
        spool.close()

    reopened = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=lambda: clock[0])
    restored = batches.AnthropicMessageBatchesAdapterV3(reopened)
    try:
        assert restored.get_message_batch("explicit-batch-id") == status
        assert restored.cancel_message_batch("explicit-batch-id") == status
        rows = _results(restored, "explicit-batch-id")
        assert [row["custom_id"] for row in rows] == ["left", "ok", "failed", "right"]
        assert rows[0]["result"] == rows[3]["result"] == {"type": "canceled"}
        success = rows[1]["result"]
        assert success["type"] == "succeeded"
        as_message = success["message"]
        assert (as_message["id"], as_message["type"], as_message["role"], as_message["model"]) == (
            "msg_ok", "message", "assistant", "local-model",
        )
        assert (as_message["stop_reason"], as_message["stop_sequence"]) == ("tool_use", None)
        assert as_message["usage"] == {"input_tokens": 10, "output_tokens": 3}
        assert as_message["content"] == [
            {"type": "thinking", "thinking": "thinking through result", "signature": ""},
            {"type": "text", "text": "third line"},
            {"type": "tool_use", "id": "toolu_result", "name": "read", "input": {"k": 1}},
        ]
        assert rows[2]["result"] == {"type": "errored", "error": {
            "type": "api_error", "message": "upstream failure",
        }}
    finally:
        reopened.close()


@pytest.mark.parametrize("finish,extras,stop_reason,sequence", [
    ("stop", {}, "end_turn", None),
    ("length", {}, "max_tokens", None),
    ("stop", {"stop_sequence": "</stop>"}, "stop_sequence", "</stop>"),
    ("content_filter", {}, "refusal", None),
])
def test_completed_batch_has_stable_sdk_result_url_and_stop_reason(finish, extras, stop_reason, sequence):
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    try:
        batch_id = adapter.submit_message_batch({"requests": [_request("one")]})["id"]
        spool.record_item_result(batch_id, "one", response_body=_completion("one", finish=finish, **extras))
        status = adapter.get_message_batch(batch_id)
        assert status["processing_status"] == "ended"
        assert status["results_url"] == f"/v1/messages/batches/{batch_id}/results"
        assert isinstance(status["expires_at"], str)
        row, = _results(adapter, batch_id)
        assert row["result"]["message"]["stop_reason"] == stop_reason
        assert row["result"]["message"]["stop_sequence"] == sequence
    finally:
        spool.close()


@pytest.mark.parametrize("payload", [
    {}, {"requests": []}, {"requests": {}}, {"requests": [_request("one")] * 10_001},
    {"requests": ["invalid"]}, {"requests": [_request("")]}, {"requests": [{"custom_id": "one", "params": []}]},
    {"requests": [_request("good"), _request("bad", messages=[])]}, {"requests": [_request("bad", max_tokens=True)]},
    {"requests": [_request("bad", max_tokens=1.5)]}, {"requests": [_request("bad", max_tokens=0)]},
    {"requests": [_request("same"), _request("same")]},
    {"requests": [_request("bad", messages=[{"role": "user", "content": [{"type": "unknown"}]}])]},
])
def test_malformed_batch_queues_nothing(payload):
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    try:
        with pytest.raises(ValueError):
            adapter.submit_message_batch(payload)
        assert spool.stats()["total_batches"] == spool.stats()["queued_items"] == 0
    finally:
        spool.close()


@pytest.mark.parametrize("arguments", ['{"x":NaN}', '{"x":1e999}'])
def test_nonfinite_tool_arguments_do_not_break_jsonl_export(arguments):
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    try:
        batch_id = adapter.submit_message_batch({"requests": [_request("one")]})["id"]
        spool.record_item_result(batch_id, "one", response_body=_completion("one", message={
            "role": "assistant", "tool_calls": [
                {"id": "toolu_1", "function": {"name": "read", "arguments": arguments}},
            ],
        }, finish="tool_calls"))
        row, = _results(adapter, batch_id)
        block, = row["result"]["message"]["content"]
        assert block["input"] == {"_raw_arguments": arguments}
    finally:
        spool.close()


def test_native_jobs_are_not_adopted_even_with_an_anthropic_looking_id():
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    try:
        _native("one", {"model": "local-model", "messages": []}, batch_id="msgbatch_native", spool=spool)
        for name in ("missing", "msgbatch_native"):
            for operation in (adapter.get_message_batch, adapter.cancel_message_batch, adapter.export_message_batch_results_jsonl):
                with pytest.raises(KeyError):
                    operation(name)
        assert spool.stats()["queued_items"] == 1
    finally:
        spool.close()


def test_concurrent_submissions_round_trip_without_an_in_memory_registry():
    spool = OfflineBatchIdleSpoolerV3()
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            submissions = list(pool.map(
                lambda i: adapter.submit_message_batch({"requests": [_request(str(i))]}), range(32),
            ))
        reloaded = batches.AnthropicMessageBatchesAdapterV3(spool)
        assert len({status["id"] for status in submissions}) == 32
        assert [reloaded.get_message_batch(status["id"]) for status in submissions] == submissions
    finally:
        spool.close()


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "anthropic_message_batches_bridge.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(batches.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_batch_completion_uses_wall_time_across_monotonic_restart_and_closed_reads_fail(tmp_path):
    wall = [1_700_000_000.0]
    original = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=lambda: 50_000.0, wall_clock=lambda: wall[0])
    adapter = batches.AnthropicMessageBatchesAdapterV3(original)
    submitted = adapter.submit_message_batch({"requests": [_request("one")]}, batch_id="restart")
    assert submitted["created_at"] == "2023-11-14T22:13:20Z"
    original.close()
    for operation in (adapter.get_message_batch, adapter.cancel_message_batch, adapter.export_message_batch_results_jsonl):
        with pytest.raises(RuntimeError, match="OfflineBatchIdleSpoolerV3 is closed"):
            operation("restart")
    wall[0] += 15
    reopened = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=lambda: 1.0, wall_clock=lambda: wall[0])
    try:
        reopened.record_item_result("restart", "one", response_body=_completion("one"))
        restored = batches.AnthropicMessageBatchesAdapterV3(reopened).get_message_batch("restart")
        assert restored["created_at"] == submitted["created_at"]
        assert restored["ended_at"] == "2023-11-14T22:13:35Z"
    finally:
        reopened.close()


def test_pending_legacy_batch_uses_persisted_unix_stamp_on_upgrade(tmp_path):
    import sqlite3

    spool = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=lambda: 50_000.0)
    adapter = batches.AnthropicMessageBatchesAdapterV3(spool, wall_clock=lambda: 1_700_000_000)
    pending = adapter.submit_message_batch({"requests": [_request("one")]}, batch_id="legacy")
    spool.close()
    # The legacy schema had no version and stored monotonic times in jobs.
    with sqlite3.connect(tmp_path / "offline-batches.sqlite3") as conn:
        conn.execute("PRAGMA user_version = 0")
    restored = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, wall_clock=lambda: 1_700_000_040)
    try:
        assert restored.get_batch_job("legacy").created_at == 1_700_000_000
        restored.record_item_result("legacy", "one", response_body=_completion("one"))
        completed = batches.AnthropicMessageBatchesAdapterV3(restored).get_message_batch("legacy")
        assert completed["created_at"] == pending["created_at"]
        assert completed["ended_at"] == "2023-11-14T22:14:00Z"
    finally:
        restored.close()
