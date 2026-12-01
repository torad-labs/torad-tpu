import json
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import sse_responses_event_streamer as sse
from models.inkling2_small.serving.openai_responses_stateful_bridge import StatefulResponsesBridgeV3

Assembler = sse.ResponsesStreamAssemblerV3


def assert_wire_order(frames):
    assert [frame.sequence_number for frame in frames] == list(range(len(frames)))
    for frame in frames:
        event, data, empty, end = frame.encode_sse().decode("utf-8").split("\n")
        assert event == f"event: {frame.event}" and empty == end == ""
        assert json.loads(data.removeprefix("data: ")) == frame.data
        assert frame.data["type"] == frame.event
        assert frame.data["sequence_number"] == frame.sequence_number


def assert_items_match_final(frames):
    added = [f.data for f in frames if f.event == "response.output_item.added"]
    done = [f.data for f in frames if f.event == "response.output_item.done"]
    final = frames[-1].data["response"]["output"]
    assert [item["output_index"] for item in added] == list(range(len(final)))
    assert [item["item"]["id"] for item in added] == [item["id"] for item in final]
    assert [item["item"] for item in done] == final


def test_frame_encodes_exact_typed_utf8_sse():
    frame = sse.ResponsesSSEFrame("response.output_text.delta", 8, {"delta": "漢\n字"})
    assert frame.encode_sse() == 'event: response.output_text.delta\ndata: {"delta":"漢\\n字"}\n\n'.encode()


def test_two_streamed_turns_chain_through_the_real_bridge():
    bridge = StatefulResponsesBridgeV3()
    turn1 = bridge.resolve_request({"input": "Use the tool.", "instructions": "Be brief."})
    first = Assembler(response_id="resp_one", model="model", resolved=turn1, bridge=bridge, created_at=123)
    frames = (
        first.open_stream()
        + first.push_reasoning_delta("Check ")
        + first.push_reasoning_delta("the source.")
        + first.push_function_call_delta(call_index=0, call_id="call_lookup", name="lookup")
        + first.push_function_call_delta(call_index=0, arguments_delta='{"name":')
        + first.push_function_call_delta(call_index=0, arguments_delta='"é"}')
        + first.finalize(
            finish_reason="tool_calls", prompt_tokens=120, cached_tokens=80,
            completion_tokens=15, reasoning_tokens=4, committed_token_ids=[3, 4, 5],
        )
    )
    assert_wire_order(frames)
    assert_items_match_final(frames)
    assert [frame.event for frame in frames] == [
        "response.created", "response.in_progress",
        "response.output_item.added", "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta", "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done", "response.reasoning_summary_part.done",
        "response.output_item.done", "response.output_item.added",
        "response.function_call_arguments.delta", "response.function_call_arguments.delta",
        "response.function_call_arguments.done", "response.output_item.done", "response.completed",
    ]
    assert all(f.data["response"]["status"] == "in_progress" for f in frames[:2])
    assert all(f.data["response"]["output"] == [] for f in frames[:2])
    reasoning_deltas = [f.data for f in frames if f.event == "response.reasoning_summary_text.delta"]
    assert all(d["item_id"] == "rs_one" and d["output_index"] == d["summary_index"] == 0 for d in reasoning_deltas)

    expected = StatefulResponsesBridgeV3(max_stored_responses=0).build_and_store_response(
        response_id="resp_one", model="model", resolved=turn1, content="",
        reasoning_content="Check the source.",
        tool_calls=[{"id": "call_lookup", "function": {"name": "lookup", "arguments": '{"name":"é"}'}}],
        finish_reason="tool_calls", prompt_tokens=120, cached_tokens=80, completion_tokens=15, reasoning_tokens=4,
    )
    assert frames[-1].data["response"] == {**expected, "created_at": 123}
    assert bridge.get_stored("resp_one").committed_token_ids == (3, 4, 5)

    turn2 = bridge.resolve_request({
        "previous_response_id": "resp_one",
        "input": [{"type": "function_call_output", "call_id": "call_lookup", "output": {"found": True}}],
    })
    assert turn2.prior_token_ids == (3, 4, 5)
    assert turn2.messages[-1] == {"role": "tool", "tool_call_id": "call_lookup", "content": '{"found":true}'}
    second = Assembler(response_id="resp_two", model="model", resolved=turn2, bridge=bridge)
    followup = (
        second.open_stream() + second.push_text_delta("Found")
        + second.push_text_delta(" it.") + second.finalize(committed_token_ids=(3, 4, 5, 6))
    )
    assert_wire_order(followup)
    assert_items_match_final(followup)
    reply = followup[-1].data["response"]
    assert reply["previous_response_id"] == "resp_one"
    assert reply["output"][0]["id"] == "msg_two"
    assert reply["output"][0]["content"][0]["text"] == "Found it."
    assert bridge.get_stored("resp_two").full_messages[-1] == {"role": "assistant", "content": "Found it."}


def test_reasoning_text_and_interleaved_tool_arguments_keep_distinct_item_indices():
    resolved = StatefulResponsesBridgeV3().resolve_request({"input": "x"})
    stream = Assembler(response_id="resp_calls", model="model", resolved=resolved)
    frames = stream.open_stream()
    assert stream.push_reasoning_delta("") == stream.push_text_delta("") == ()
    frames += stream.push_reasoning_delta("Think.") + stream.push_text_delta("First. ")
    frames += stream.push_function_call_delta(call_index=0, call_id="call_0", name="one", arguments_delta='{"x":')
    frames += stream.push_function_call_delta(call_index=1, call_id="call_1", name="two", arguments_delta="[")
    frames += stream.push_function_call_delta(call_index=0, arguments_delta="1}")
    frames += stream.push_function_call_delta(call_index=1, arguments_delta="2]")
    frames += stream.finalize()

    assert_wire_order(frames)
    assert_items_match_final(frames)
    assert [f.data["output_index"] for f in frames if f.event == "response.function_call_arguments.delta"] == [2, 3, 2, 3]
    assert [item["id"] for item in frames[-1].data["response"]["output"]] == [
        "rs_calls", "msg_calls", "fc_calls_0", "fc_calls_1",
    ]
    assert [f.data["arguments"] for f in frames if f.event == "response.function_call_arguments.done"] == ['{"x":1}', "[2]"]


def test_empty_incomplete_stream_emits_empty_message_like_the_bridge():
    resolved = StatefulResponsesBridgeV3().resolve_request({"input": "x"})
    stream = Assembler(response_id="resp_empty", model="model", resolved=resolved, created_at=10)
    frames = stream.open_stream() + stream.finalize(finish_reason="length")
    assert_wire_order(frames)
    assert_items_match_final(frames)
    assert [f.event for f in frames[2:]] == [
        "response.output_item.added", "response.content_part.added", "response.output_text.done",
        "response.content_part.done", "response.output_item.done", "response.incomplete",
    ]
    final = frames[-1].data["response"]
    assert final["created_at"] == 10
    assert final["status"] == "incomplete"
    assert final["incomplete_details"] == {"reason": "max_output_tokens"}
    assert final["output"][0]["content"] == [{"type": "output_text", "text": "", "annotations": []}]
    with pytest.raises(RuntimeError):
        stream.finalize()


def test_failed_stream_has_terminal_error_and_does_not_store_partial_turn():
    bridge = StatefulResponsesBridgeV3()
    stream = Assembler(
        response_id="resp_broken", model="model", resolved=bridge.resolve_request({"input": "x"}), bridge=bridge,
    )
    frames = stream.open_stream() + stream.push_text_delta("partial") + stream.fail("overloaded", "Try again.")
    assert_wire_order(frames)
    assert frames[-1].event == "response.failed"
    response = frames[-1].data["response"]
    assert response["status"] == "failed"
    assert response["error"] == {"code": "overloaded", "message": "Try again."}
    assert bridge.get_stored("resp_broken") is None
    with pytest.raises(RuntimeError):
        stream.finalize()
    with pytest.raises(RuntimeError):
        stream.push_text_delta("late")


def test_invalid_metadata_does_not_close_active_items_or_consume_sequence_numbers():
    turn = StatefulResponsesBridgeV3().resolve_request({"input": "x", "store": False})
    stream = Assembler(response_id="resp_validation", model="model", resolved=turn)
    frames = stream.open_stream() + stream.push_text_delta("x")
    with pytest.raises(ValueError):
        stream.push_function_call_delta(call_index=0, arguments_delta="{}")
    with pytest.raises(ValueError):
        stream.push_function_call_delta(call_index=2, call_id="call_2", name="third")
    frames += stream.push_text_delta("y")
    frames += stream.push_function_call_delta(call_index=0, call_id="call_0", name="one", arguments_delta="{}")
    with pytest.raises(ValueError):
        stream.push_function_call_delta(call_index=0, call_id="conflict")
    frames += stream.finalize()
    assert_wire_order(frames)
    assert_items_match_final(frames)


def test_cython_translates_sse_assembler_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(sse.__file__).name
    shutil.copyfile(sse.__file__, source)
    cythonize(
        [Extension("_sse_responses_event_streamer_test", [str(source)])],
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


def test_resumed_channels_close_items_and_store_the_exact_ordered_final_response():
    bridge = StatefulResponsesBridgeV3()
    turn = bridge.resolve_request({"input": "x"}, owner_id="alice")
    stream = Assembler(response_id="resp_segments", model="model", resolved=turn, bridge=bridge, created_at=12)
    frames = stream.open_stream()
    frames += stream.push_text_delta("first")
    frames += stream.push_reasoning_delta("think")
    frames += stream.push_text_delta("second")
    frames += stream.push_function_call_delta(call_index=0, call_id="call_0", name="one", arguments_delta="{}")
    frames += stream.push_text_delta("third")
    frames += stream.push_function_call_delta(call_index=1, call_id="call_1", name="two", arguments_delta="[]")
    frames += stream.push_reasoning_delta("again")
    frames += stream.finalize(finish_reason="length", completion_tokens=14)
    assert_wire_order(frames)
    assert_items_match_final(frames)
    response = frames[-1].data["response"]
    assert [item["type"] for item in response["output"]] == [
        "message", "reasoning", "message", "function_call", "message", "function_call", "reasoning",
    ]
    assert len({item["id"] for item in response["output"]}) == 7
    assert [item["status"] for item in response["output"]] == ["completed"] * 6 + ["incomplete"]
    saved = bridge.get_stored("resp_segments", owner_id="alice")
    assert saved.response_object == response
    assert saved.full_messages[-1]["content"] == "firstsecondthird"
    assert saved.full_messages[-1]["reasoning_content"] == "thinkagain"
    assert bridge.get_stored("resp_segments") is None
