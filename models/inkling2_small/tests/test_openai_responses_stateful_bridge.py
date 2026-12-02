from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import openai_responses_stateful_bridge as responses

Bridge = responses.StatefulResponsesBridgeV3

TOOL = {
    "type": "function", "name": "lookup", "description": "Look up a value",
    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
    "strict": True,
}
CALL = {
    "id": "call_lookup", "index": 0, "type": "function",
    "function": {"name": "lookup", "arguments": '{"key":"docs"}'},
}


def test_responses_input_tools_and_text_format_translate_to_chat():
    bridge = Bridge()
    schema = {"type": "object", "properties": {}}
    turn = bridge.resolve_request({
        "instructions": "Reply in JSON.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
            {"type": "input_text", "text": "Again"},
            {"type": "function_call_output", "call_id": "call_x", "output": {"found": "é"}},
        ],
        "tools": [TOOL],
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "reply", "schema": schema, "strict": True}},
        "max_output_tokens": 250,
        "temperature": 0.0,
        "top_p": 0.95,
        "store": False,
    })
    assert turn.messages == [
        {"role": "system", "content": "Reply in JSON."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        {"role": "user", "content": "Again"},
        {"role": "tool", "tool_call_id": "call_x", "content": '{"found":"é"}'},
    ]
    assert turn.tools == [{"type": "function", "function": {k: v for k, v in TOOL.items() if k != "type"}}]
    assert turn.response_format == {
        "type": "json_schema", "json_schema": {"name": "reply", "schema": schema, "strict": True},
    }
    assert (turn.reasoning_effort, turn.max_tokens, turn.temperature, turn.top_p) == ("low", 250, 0, 0.95)
    assert turn.previous_response_id is None and turn.prior_token_ids is None and not turn.store


@pytest.mark.parametrize("kind", ["text", "json_object"])
def test_non_schema_text_formats_use_chat_shape(kind):
    bridge = Bridge()
    turn = bridge.resolve_request({"input": "x", "text": {"format": {"type": kind}}})
    assert turn.response_format == {"type": kind}


def test_followup_sends_only_tool_output_and_keeps_committed_prefix_tokens():
    bridge = Bridge()
    turn = bridge.resolve_request({
        "input": "Run lookup.", "instructions": "Use tools.", "tools": [TOOL],
        "reasoning": {"effort": "medium"},
    })
    reply = bridge.build_and_store_response(
        response_id="resp_parent", model="model", resolved=turn, content="I found it.",
        reasoning_content="Check the source.", tool_calls=[CALL], finish_reason="tool_calls",
        prompt_tokens=120, cached_tokens=80, completion_tokens=16, reasoning_tokens=5,
        committed_token_ids=(17, 31, 43),
    )
    assert reply["id"] == "resp_parent" and reply["object"] == "response"
    assert reply["status"] == "completed" and reply["previous_response_id"] is None
    assert [item["type"] for item in reply["output"]] == ["reasoning", "message", "function_call"]
    reasoning, message, function = reply["output"]
    assert reasoning["summary"][0]["text"] == "Check the source."
    assert message["role"] == "assistant"
    assert message["content"][0]["type"] == "output_text"
    assert message["content"][0]["text"] == "I found it."
    assert (function["call_id"], function["name"], function["arguments"]) == (
        "call_lookup", "lookup", '{"key":"docs"}',
    )
    assert reply["usage"] == {
        "input_tokens": 120, "input_tokens_details": {"cached_tokens": 80},
        "output_tokens": 16, "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 136,
    }

    followup = bridge.resolve_request({
        "previous_response_id": reply["id"],
        "input": [{"type": "function_call_output", "call_id": function["call_id"], "output": "Found."}],
    })
    assert followup.prior_token_ids == (17, 31, 43)
    assert followup.reasoning_effort == "medium"
    assert followup.tools == turn.tools
    assert followup.messages[:2] == turn.messages
    assert followup.messages[2] == {
        "role": "assistant", "content": "I found it.", "reasoning_content": "Check the source.",
        "tool_calls": [{"id": "call_lookup", "type": "function", "function": CALL["function"]}],
    }
    assert followup.messages[3] == {"role": "tool", "tool_call_id": "call_lookup", "content": "Found."}
    child = bridge.build_and_store_response(
        model="model", resolved=followup, content="Done.", committed_token_ids=[17, 31, 43, 62],
    )
    assert child["id"].startswith("resp_") and child["id"] != reply["id"]
    assert child["previous_response_id"] == reply["id"]
    assert bridge.resolve_request({
        "previous_response_id": child["id"], "input": "One more.",
    }).prior_token_ids == (17, 31, 43, 62)


def test_only_prompt_compatible_followups_receive_prior_token_ids():
    bridge = Bridge()
    parent = bridge.resolve_request({
        "instructions": "Original", "tools": [TOOL], "input": "Hi", "reasoning": {"effort": "low"},
    })
    bridge.build_and_store_response(
        response_id="resp_parent", model="model", resolved=parent, content="Hello", committed_token_ids=[1, 2],
    )
    body = {"previous_response_id": "resp_parent", "input": "Next"}
    match = bridge.resolve_request({**body, "instructions": "Original", "tools": parent.tools})
    assert match.prior_token_ids == (1, 2)
    for override in (
        {"instructions": "Revised"}, {"tools": []}, {"reasoning": {"effort": "high"}}, {"model": "different"},
    ):
        assert bridge.resolve_request({**body, **override}).prior_token_ids is None
    revised = bridge.resolve_request({**body, "instructions": "Revised"})
    assert revised.messages[0] == {"role": "system", "content": "Revised"}
    assert revised.messages[1:] == match.messages[1:]
    clear = bridge.resolve_request({**body, "instructions": None})
    assert clear.messages == match.messages[1:]


def test_override_does_not_remove_a_system_message_from_prior_input():
    bridge = Bridge()
    prior = bridge.resolve_request({
        "input": [{"role": "system", "content": "Keep this."}, {"role": "user", "content": "Question."}],
    })
    bridge.build_and_store_response(
        response_id="resp_system", model="model", resolved=prior, content="Answer",
    )
    next_turn = bridge.resolve_request({
        "previous_response_id": "resp_system", "instructions": "Add this.", "input": "Follow up.",
    })
    assert next_turn.messages[:3] == [{"role": "system", "content": "Add this."}] + prior.messages


def test_length_finish_sets_incomplete_status_and_store_false_does_not_keep_transcript():
    bridge = Bridge()
    turn = bridge.resolve_request({"input": "x", "store": False})
    reply = bridge.build_and_store_response(
        response_id="resp_nonstored", model="model", resolved=turn, content="Partial", finish_reason="length",
    )
    assert reply["status"] == "incomplete"
    assert reply["incomplete_details"] == {"reason": "max_output_tokens"}
    assert reply["output"][0]["status"] == "incomplete"
    assert bridge.get_stored(reply["id"]) is None
    with pytest.raises(KeyError, match="resp_nonstored"):
        bridge.resolve_request({"previous_response_id": reply["id"], "input": "Follow up."})


def test_ttl_uses_creation_time_and_a_read_refreshes_only_lru_position():
    now = [0.0]
    bridge = Bridge(max_stored_responses=2, ttl_seconds=5.0, clock=lambda: now[0])
    turn = bridge.resolve_request({"input": "prompt"})

    def store(response_id):
        return bridge.build_and_store_response(response_id=response_id, model="model", resolved=turn, content="x")

    store("resp_a")
    now[0] = 1
    store("resp_b")
    now[0] = 2
    assert bridge.get_stored("resp_a").response_id == "resp_a"
    now[0] = 3
    store("resp_c")
    assert bridge.get_stored("resp_b") is None
    now[0] = 5
    with pytest.raises(KeyError, match="resp_a"):
        bridge.resolve_request({"previous_response_id": "resp_a", "input": "after TTL"})
    assert bridge.stats()["expired"] == 1
    assert bridge.stats()["evictions"] == 1
    assert bridge.delete_stored("resp_c")
    assert not bridge.delete_stored("resp_c")
    assert bridge.stats()["stored_responses"] == 0


def test_callers_cannot_mutate_stored_history_through_views_or_response_items():
    bridge = Bridge()
    body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Original"}]}],
            "tools": [TOOL]}
    turn = bridge.resolve_request(body)
    reply = bridge.build_and_store_response(
        response_id="resp_mutation", model="model", resolved=turn, content="", tool_calls=[CALL],
    )
    assert [item["type"] for item in reply["output"]] == ["function_call"]
    assert reply["output"][0]["call_id"] == "call_lookup"
    reply["output"][0]["name"] = "mutated"
    turn.messages[0]["content"][0]["text"] = "mutated"
    turn.tools[0]["function"]["parameters"].clear()
    view = bridge.get_stored("resp_mutation")
    view.full_messages[0]["content"][0]["text"] = "mutated again"
    view.tools[0]["function"]["description"] = "changed"
    followup = bridge.resolve_request({"previous_response_id": "resp_mutation", "input": "next"})
    assert followup.messages[0]["content"][0]["text"] == "Original"
    assert followup.tools[0]["function"]["parameters"] == TOOL["parameters"]
    assert followup.messages[1]["tool_calls"][0]["function"]["name"] == "lookup"


@pytest.mark.parametrize("input_value", [
    7, {"role": "user", "content": "x"}, [7],
    [{"type": "input_text", "text": 5}],
    [{"type": "function_call_output", "output": "x"}],
    [{"type": "function_call_output", "call_id": "call_a"}],
    [{"type": "message", "role": "unknown", "content": "x"}],
    [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": False}]}],
])
def test_invalid_input_is_rejected_without_storing_anything(input_value):
    bridge = Bridge()
    with pytest.raises(ValueError):
        bridge.resolve_request({"input": input_value})
    assert bridge.stats()["stored_responses"] == 0


def test_concurrent_resolve_store_and_lookup_keep_independent_transcripts():
    bridge = Bridge(max_stored_responses=64)

    def run(i):
        turn = bridge.resolve_request({"input": f"prompt {i}"})
        response = bridge.build_and_store_response(
            model="model", resolved=turn, content=f"answer {i}", committed_token_ids=[i]
        )
        followup = bridge.resolve_request({"previous_response_id": response["id"], "input": "next"})
        assert [msg["content"] for msg in followup.messages] == [f"prompt {i}", f"answer {i}", "next"]
        return followup.prior_token_ids

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(run, range(48))) == [(i,) for i in range(48)]
    assert bridge.stats()["stored_responses"] == 48
    assert bridge.stats()["hits"] == 48


def test_cython_translates_responses_bridge_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(responses.__file__).name
    shutil.copyfile(responses.__file__, source)
    cythonize(
        [Extension("_openai_responses_stateful_bridge_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()


def test_owned_responses_are_indistinguishable_from_missing_to_other_principals():
    bridge = Bridge()
    original = bridge.resolve_request({"input": "private transcript"}, owner_id="alice")
    saved = bridge.build_and_store_response(
        model="model", resolved=original, content="alice answer", owner_id="alice",
        committed_token_ids=[1, 2],
    )
    response_id = saved["id"]
    followup = {"input": "continue", "previous_response_id": response_id}
    for owner in ("bob", None):
        assert bridge.get_stored(response_id, owner_id=owner) is None
        assert not bridge.delete_stored(response_id, owner_id=owner)
        with pytest.raises(KeyError):
            bridge.resolve_request(followup, owner_id=owner)
    assert bridge.resolve_request(followup, owner_id="alice").prior_token_ids == (1, 2)
    assert bridge.resolve_request(followup, tenant_id="alice").prior_token_ids == (1, 2)
    assert bridge.get_stored(response_id, owner_id="alice").owner_id == "alice"
    assert bridge.get_stored(response_id, tenant_id="alice").tenant_id == "alice"
    assert bridge.delete_stored(response_id, owner_id="alice")
    assert bridge.get_stored(response_id, owner_id="alice") is None

    public = bridge.build_and_store_response(
        model="model", resolved=bridge.resolve_request({"input": "single tenant"}), content="ok",
    )
    assert bridge.get_stored(public["id"]) is not None
    assert bridge.get_stored(public["id"], owner_id="alice") is None
    assert not bridge.delete_stored(public["id"], owner_id="alice")


def test_stored_response_object_is_an_exact_detached_wire_snapshot():
    bridge = Bridge()
    reply = bridge.build_and_store_response(
        model="model", resolved=bridge.resolve_request({"input": "internal prompt"}),
        content="answer", finish_reason="length", prompt_tokens=23, completion_tokens=4,
    )
    view = bridge.get_stored(reply["id"])
    assert view.response_object == reply
    assert "full_messages" not in view.response_object
    reply["output"][0]["content"][0]["text"] = "changed"
    view.response_object["usage"]["output_tokens_details"]["reasoning_tokens"] = 55
    fresh = bridge.get_stored(reply["id"]).response_object
    assert fresh["output"][0]["content"][0]["text"] == "answer"
    assert fresh["usage"]["output_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_oversized_sampling_integer_is_a_client_validation_error(field):
    with pytest.raises(ValueError, match=field):
        Bridge().resolve_request({"input": "x", field: 10**400})


def test_a_busy_tenant_evicts_its_own_responses_not_other_tenants():
    bridge = Bridge(max_stored_responses=3)
    quiet = bridge.resolve_request({"input": "waiting on a tool"}, owner_id="quiet")
    bridge.build_and_store_response(
        response_id="resp_quiet", model="model", resolved=quiet, content="x", owner_id="quiet",
    )
    busy = bridge.resolve_request({"input": "burst"}, owner_id="busy")
    for n in range(5):
        bridge.build_and_store_response(
            response_id=f"resp_busy_{n}", model="model", resolved=busy, content="x", owner_id="busy",
        )
    assert bridge.get_stored("resp_quiet", owner_id="quiet") is not None
    assert [bridge.get_stored(f"resp_busy_{n}", owner_id="busy") is not None for n in range(5)] == [
        False, False, False, True, True,
    ]
    assert bridge.stats()["evictions"] == 3
