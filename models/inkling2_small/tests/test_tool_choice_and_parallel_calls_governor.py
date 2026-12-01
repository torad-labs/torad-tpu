"""Protocol normalization and enforcement on completed assistant turns."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import tool_choice_and_parallel_calls_governor as governor
from models.inkling2_small.serving.tool_call_schema_healer import DeterministicToolCallHealerV3
from models.inkling2_small.serving.tool_choice_and_parallel_calls_governor import (
    ToolChoiceAndParallelGovernorV3,
    ToolChoiceConstraintError,
)


def _chat_tool(name, **fields):
    return {"type": "function", "function": {"name": name, **fields}}


def _chat_call(name, arguments="{}", *, call_id="call-a"):
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": arguments}}


@pytest.mark.parametrize("protocol,tools,choice,parallel", [
    ("chat", [_chat_tool("other"), _chat_tool("wanted")],
     {"type": "function", "function": {"name": "wanted"}}, False),
    ("responses", [{"type": "function", "name": "wanted"}, {"type": "function", "name": "other"}],
     {"type": "function", "name": "wanted"}, False),
    ("responses", [_chat_tool("wanted"), _chat_tool("other")],
     {"type": "function", "function": {"name": "wanted"}}, True),
    ("anthropic", [{"name": "other"}, {"name": "wanted"}],
     {"type": "tool", "name": "wanted", "disable_parallel_tool_use": True}, None),
])
def test_every_named_choice_emits_only_the_named_schema_and_exact_hint(protocol, tools, choice, parallel):
    subject = ToolChoiceAndParallelGovernorV3()
    if protocol == "anthropic":
        plan = subject.resolve_anthropic_messages(tools, choice)
        parallel = False
    else:
        resolve = subject.resolve_openai_chat if protocol == "chat" else subject.resolve_openai_responses
        plan = resolve(tools, choice, parallel_tool_calls=parallel)
    assert plan.mode == "named"
    assert plan.forced_tool_name == "wanted"
    assert plan.effective_tools == (_chat_tool("wanted"),)
    assert plan.jump_forward_prefix_text == '<tool_call>\n{"name": "wanted", "arguments": '
    assert plan.allow_parallel_calls is parallel
    assert plan.stop_after_first_tool_call is (not parallel)


def test_normalized_schema_is_detached_and_preserves_strict_schema_for_the_healer():
    subject = ToolChoiceAndParallelGovernorV3()
    schema = {"type": "object", "properties": {"count": {"type": "integer"}},
              "required": ["count"], "additionalProperties": False}
    tools = [{"name": "pick", "strict": True, "description": "Pick items", "input_schema": schema}]
    plan = subject.resolve_anthropic_messages(tools)
    schema["properties"]["count"]["type"] = "string"
    compiled = DeterministicToolCallHealerV3.compile_tools(plan.effective_tools)
    _, audit = DeterministicToolCallHealerV3().validate_and_heal_call(_chat_call("pick", '{"count":1}'), compiled)
    assert audit.status == "valid" and audit.strict
    assert plan.mode == "auto" and plan.jump_forward_prefix_text is None


def test_named_hint_encodes_the_name_as_json_not_as_raw_interpolation():
    subject = ToolChoiceAndParallelGovernorV3()
    name = 'name"\nwith-backslash\\'
    plan = subject.resolve_openai_responses([_chat_tool(name)], {"type": "function", "name": name})
    assert json.loads(plan.jump_forward_prefix_text.split("\n", 1)[1] + "{}}") == {
        "name": name, "arguments": {},
    }


def test_default_modes_and_disabled_tools_do_not_add_prompt_definitions():
    subject = ToolChoiceAndParallelGovernorV3()
    for resolve in (subject.resolve_openai_chat, subject.resolve_openai_responses, subject.resolve_anthropic_messages):
        assert resolve(None).mode == "none"
        assert resolve([_chat_tool("yes")]).mode == "auto"
    plan = subject.resolve_openai_chat([_chat_tool("hidden")], "none", parallel_tool_calls=False)
    assert plan.effective_tools == () and plan.forced_tool_name is None
    assert not plan.stop_after_first_tool_call and plan.jump_forward_prefix_text is None
    plan = subject.resolve_anthropic_messages([{"name": "hidden"}], {"type": "none"})
    assert plan.effective_tools == ()


@pytest.mark.parametrize("protocol,choice", [
    ("chat", "required"), ("responses", "required"), ("anthropic", {"type": "any"}),
    ("chat", {"type": "function", "function": {"name": "missing"}}),
    ("responses", {"type": "function", "name": "missing"}),
    ("anthropic", {"type": "tool", "name": "missing"}),
])
def test_required_and_named_choices_cant_select_from_no_tools(protocol, choice):
    subject = ToolChoiceAndParallelGovernorV3()
    resolve = {
        "chat": subject.resolve_openai_chat,
        "responses": subject.resolve_openai_responses,
        "anthropic": subject.resolve_anthropic_messages,
    }[protocol]
    with pytest.raises(ToolChoiceConstraintError):
        resolve([], choice)
    if isinstance(choice, dict) and choice["type"] != "any":
        with pytest.raises(ToolChoiceConstraintError):
            resolve([_chat_tool("present")], choice)


def test_invalid_choices_flags_and_ambiguous_schema_names_are_rejected():
    subject = ToolChoiceAndParallelGovernorV3()
    tools = [_chat_tool("read")]
    for value in ("any", {"type": "function", "name": "read"}, {"type": "function", "function": {}}, 1):
        with pytest.raises(ToolChoiceConstraintError):
            subject.resolve_openai_chat(tools, value)
    with pytest.raises(ToolChoiceConstraintError):
        subject.resolve_openai_responses(tools, parallel_tool_calls="false")
    with pytest.raises(ToolChoiceConstraintError):
        subject.resolve_anthropic_messages(tools, {"type": "auto", "disable_parallel_tool_use": 1})
    with pytest.raises(ToolChoiceConstraintError):
        subject.resolve_openai_responses([*tools, {"name": "read"}])


def test_none_strips_unexpected_calls_and_strict_mode_raises_instead_of_releasing_them():
    subject = ToolChoiceAndParallelGovernorV3()
    plan = subject.resolve_openai_chat([_chat_tool("private-tool")], "none")
    output = subject.postprocess_assistant_output(plan, text="private-text", tool_calls=[_chat_call("private-tool")])
    assert output.text == "private-text" and output.tool_calls == ()
    assert output.stripped_forbidden_count == 1 and output.clamped_parallel_count == 0
    assert output.constraint_satisfied and output.violation_reason is None

    with pytest.raises(ToolChoiceConstraintError, match="tool_calls_forbidden"):
        subject.postprocess_assistant_output(plan, text="private-text", tool_calls=[_chat_call("private-tool")], strict=True)
    just_text = subject.postprocess_assistant_output(plan, text="expected", tool_calls=[], strict=True)
    assert just_text.constraint_satisfied


def test_required_and_any_report_missing_calls_and_never_treat_an_unknown_tool_as_valid():
    subject = ToolChoiceAndParallelGovernorV3()
    plans = (
        subject.resolve_openai_chat([_chat_tool("read")], "required"),
        subject.resolve_anthropic_messages([{"name": "read"}], {"type": "any"}),
    )
    for plan in plans:
        assert plan.mode == "required"
        for calls in ([], [_chat_call("unknown")]):
            result = subject.postprocess_assistant_output(plan, text="answer", tool_calls=calls)
            assert not result.constraint_satisfied and not result.tool_calls
            assert result.violation_reason == "required_tool_call_missing"
            with pytest.raises(ToolChoiceConstraintError, match="required_tool_call_missing"):
                subject.postprocess_assistant_output(plan, text="answer", tool_calls=calls, strict=True)
        assert subject.postprocess_assistant_output(plan, text="", tool_calls=[_chat_call("read")]).constraint_satisfied


def test_named_rejects_missing_and_wrong_calls_and_recovers_the_first_valid_call_when_not_strict():
    subject = ToolChoiceAndParallelGovernorV3()
    plan = subject.resolve_openai_responses(
        [_chat_tool("read"), _chat_tool("write")], {"type": "function", "name": "read"}, parallel_tool_calls=False,
    )
    for calls, reason in (([], "forced_tool_call_missing"), ([_chat_call("write")], "wrong_tool_called")):
        result = subject.postprocess_assistant_output(plan, text="", tool_calls=calls)
        assert not result.constraint_satisfied and result.violation_reason == reason and result.tool_calls == ()
        with pytest.raises(ToolChoiceConstraintError, match=reason):
            subject.postprocess_assistant_output(plan, text="", tool_calls=calls, strict=True)

    first = {"type": "function_call", "call_id": "first", "name": "read", "arguments": '{"first":true}'}
    second = {"type": "tool_use", "id": "second", "name": "read", "input": {}}
    mixed = [_chat_call("write"), first, second]
    result = subject.postprocess_assistant_output(plan, text="intro", tool_calls=mixed)
    assert result.tool_calls == (first,)
    assert result.clamped_parallel_count == 2 and result.stripped_forbidden_count == 1
    assert result.constraint_satisfied
    with pytest.raises(ToolChoiceConstraintError, match="wrong_tool_called"):
        subject.postprocess_assistant_output(plan, text="", tool_calls=mixed, strict=True)


def test_anthropic_disable_parallel_clamps_but_parallel_named_keeps_same_name_calls():
    subject = ToolChoiceAndParallelGovernorV3()
    docs = [{"name": "read"}, {"name": "other"}]
    first, second = _chat_call("read", call_id="first"), _chat_call("read", call_id="second")
    nonparallel = subject.resolve_anthropic_messages(docs, {"type": "auto", "disable_parallel_tool_use": True})
    assert nonparallel.stop_after_first_tool_call
    outcome = subject.postprocess_assistant_output(nonparallel, text="", tool_calls=[first, second], strict=True)
    assert outcome.tool_calls == (first,) and outcome.clamped_parallel_count == 1 and outcome.constraint_satisfied
    outcome.tool_calls[0]["function"]["arguments"] = "detached"
    assert first["function"]["arguments"] == "{}"

    parallel = subject.resolve_anthropic_messages(docs, {"type": "tool", "name": "read"})
    assert parallel.allow_parallel_calls and not parallel.stop_after_first_tool_call
    outcome = subject.postprocess_assistant_output(parallel, text="", tool_calls=[first, second])
    assert outcome.tool_calls == (first, second) and outcome.clamped_parallel_count == 0


def test_counters_are_thread_safe_and_never_retain_turn_or_tool_contents():
    subject = ToolChoiceAndParallelGovernorV3()

    def process(_):
        plan = subject.resolve_openai_chat([_chat_tool("sensitive-name")], "none")
        return subject.postprocess_assistant_output(
            plan, text="private-text", tool_calls=[_chat_call("sensitive-name", "private-argument")],
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(process, range(64)))
    assert all(result.tool_calls == () for result in results)
    stats = subject.stats()
    assert stats["plans_resolved"] == stats["postprocessed_turns"] == stats["stripped_forbidden_calls"] == 64
    assert all(type(value) is int for value in stats.values())
    assert "private-" not in repr(stats) and "sensitive-name" not in repr(subject.__dict__)


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "tool_choice_and_parallel_calls_governor.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(governor.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_http_endpoints_enforce_tool_choice_none_and_parallel_clamping():
    import queue as std_queue
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app

    def fake_submit(prompt_tokens, **_kwargs):
        q: std_queue.Queue = std_queue.Queue()
        q.put({
            "content": "Calling tools",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "alpha", "arguments": "{}"}},
                {"id": "call_2", "type": "function", "function": {"name": "alpha", "arguments": "{}"}},
            ],
        })
        q.put({"done": True, "finish_reason": "tool_calls", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 4})
        q.put(None)
        return "req_tc", q

    fake_sched = SimpleNamespace(
        engine=SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None),
        use_dspark=False, _active={}, _prefilling={}, _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True), submit=fake_submit,
    )
    fake_tok = SimpleNamespace(
        get_vocab_size=lambda: 201_088,
        encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[1, 2, 3, 4]),
    )
    app = build_v3_app(fake_sched, fake_tok, model_id="inkling-v3", max_context=8192)
    tools = [{"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}}]
    with TestClient(app) as client:
        # 1. tool_choice="none" strips stray tool calls and resets finish_reason to "stop"
        r_none = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": "none"},
        )
        assert r_none.status_code == 200
        c0 = r_none.json()["choices"][0]
        assert "tool_calls" not in c0["message"]
        assert c0["finish_reason"] == "stop"

        # 2. parallel_tool_calls=False clamps 2 calls to 1
        r_serial = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools, "parallel_tool_calls": False},
        )
        assert r_serial.status_code == 200
        assert len(r_serial.json()["choices"][0]["message"]["tool_calls"]) == 1

        # 3. Unknown forced tool -> 400
        r_bad = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "missing"}},
            },
        )
        assert r_bad.status_code == 400
