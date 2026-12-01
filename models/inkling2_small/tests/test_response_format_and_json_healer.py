"""Both OpenAI request shapes must enforce the same output contract."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import response_format_and_json_healer as formats
from models.inkling2_small.serving.response_format_and_json_healer import (
    ResponseFormatAndJSONCoordinatorV3,
    ResponseFormatValidationError,
)


def chat_schema(schema, **overrides):
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, **overrides}}


def test_text_mode_neither_parses_nor_removes_fences():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    raw = '  ```json\nNot JSON\n```  '
    plans = (
        coordinator.resolve_openai_chat(None),
        coordinator.resolve_openai_chat({"type": "text"}),
        coordinator.resolve_openai_responses(None),
        coordinator.resolve_openai_responses({}),
        coordinator.resolve_openai_responses({"format": {"type": "text"}, "verbosity": "low"}),
    )
    for plan in plans:
        assert plan.mode == "text"
        assert plan.system_instruction_hint is plan.schema_name is plan.json_schema is None
        assert not plan.strict
        output = coordinator.validate_and_extract_output(plan, raw)
        assert output.raw_text == raw and output.valid
        assert output.clean_json_text is output.parsed_value is output.validation_error is None
        assert not output.stripped_markdown_fence


def test_chat_responses_and_sdk_wrapper_make_equivalent_detached_schema_plans():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    schema = {"type": "object", "properties": {"value": {"type": ["string", "null"]}}}
    chat = chat_schema(schema, strict=True)
    first = coordinator.resolve_openai_chat(chat)
    second = coordinator.resolve_openai_responses({"format": {"type": "json_schema", **chat["json_schema"]}})
    third = coordinator.resolve_openai_responses({"format": chat})
    assert first == second == third
    assert first.schema_name == "answer" and first.strict
    assert "no Markdown fences" in first.system_instruction_hint
    assert json.dumps(schema, separators=(",", ":")) in first.system_instruction_hint
    schema["properties"]["value"]["type"].append("integer")
    assert first.json_schema["properties"]["value"]["type"] == ["string", "null"]
    assert coordinator.validate_and_extract_output(first, '{"value":null}').valid
    assert not coordinator.validate_and_extract_output(first, '{"value":1}').valid
    assert not coordinator.validate_and_extract_output(first, '{"other":null}').valid


@pytest.mark.parametrize("route,payload", [
    ("chat", "json_object"),
    ("chat", {}),
    ("chat", {"type": []}),
    ("chat", {"type": "yaml"}),
    ("chat", {"type": "json_schema", "name": "flat", "schema": {}}),
    ("chat", {"type": "json_schema", "json_schema": {"schema": {}}}),
    ("chat", chat_schema({}, name="  ")),
    ("chat", chat_schema([], strict=True)),
    ("chat", chat_schema({}, strict=1)),
    ("responses", []),
    ("responses", {"format": "text"}),
    ("responses", {"format": {"type": "json_schema", "json_schema": None}}),
    ("responses", {"format": {"type": "json_schema", "name": "bad", "schema": {}, "strict": "false"}}),
])
def test_malformed_format_is_a_request_validation_error(route, payload):
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    resolve = coordinator.resolve_openai_chat if route == "chat" else coordinator.resolve_openai_responses
    with pytest.raises(ResponseFormatValidationError):
        resolve(payload)


def test_schema_copy_rejects_cycles_and_excessive_depth_even_inside_annotations():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    cyclic = {"type": "object"}
    cyclic["properties"] = {"child": cyclic}
    for schema in (cyclic, {"default": [cyclic]}):
        with pytest.raises(ResponseFormatValidationError):
            coordinator.resolve_openai_chat(chat_schema(schema))

    value = None
    for _ in range(400):
        value = [value]
    with pytest.raises(ResponseFormatValidationError):
        coordinator.resolve_openai_chat(chat_schema({"default": value}))

    leaf = {"type": "string"}
    coordinator.resolve_openai_chat(chat_schema({"properties": {"a": leaf, "b": leaf}}))


@pytest.mark.parametrize("schema", [
    {"type": []}, {"properties": {"a": False}}, {"required": "a"}, {"additionalProperties": 1},
    {"items": []}, {"minItems": 2, "maxItems": 1}, {"enum": []}, {"anyOf": []}, {"oneOf": [5]},
    {"minimum": True}, {"maximum": float("inf")}, {"minimum": 2, "maximum": 1},
    {"properties": {"a": {"unsupportedKeyword": True}}},
])
def test_malformed_or_unsupported_schema_rules_fail_at_resolution(schema):
    with pytest.raises(ResponseFormatValidationError):
        ResponseFormatAndJSONCoordinatorV3().resolve_openai_chat(chat_schema(schema))


def test_json_object_cleans_only_a_complete_json_document_and_never_rewrites_its_contents():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    plan = coordinator.resolve_openai_chat({"type": "json_object"})
    assert plan == coordinator.resolve_openai_responses({"format": {"type": "json_object"}})
    assert plan.system_instruction_hint and not plan.strict
    for opening in ("```json", "```", "```JSON"):
        raw = f'  {opening}\r\n  {{ "x": "```" }} \r\n```  '
        result = coordinator.validate_and_extract_output(plan, raw)
        assert result.raw_text == raw and result.valid and result.stripped_markdown_fence
        assert result.clean_json_text == '{ "x": "```" }'
        assert result.parsed_value == {"x": "```"} and result.validation_error is None

    result = coordinator.validate_and_extract_output(plan, ' \n\t{"ok":true}\r ')
    assert result.valid and not result.stripped_markdown_fence
    assert result.clean_json_text == '{"ok":true}'
    result = coordinator.validate_and_extract_output(plan, "```\n[]\n```")
    assert not result.valid and result.stripped_markdown_fence
    assert result.parsed_value == [] and result.clean_json_text == "[]" and result.validation_error


@pytest.mark.parametrize("raw", [
    'prelude\n```json\n{}\n```', '```json\n{}\n```\ntrailing prose', '```python\n{}\n```',
    '```json\nnot JSON\n```', '```json\n{} {}\n```', '```json\n{}',
    '{"bad":NaN}', '{"bad":Infinity}', '{"bad":-Infinity}', '{"bad":1e400}',
    '{"x": 1, "x": 2}', '{"bad":3,}', '{"bad":"\x01"}', ' {}',
])
def test_invalid_json_is_not_salvaged_or_returned_as_clean_text(raw):
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    plan = coordinator.resolve_openai_chat({"type": "json_object"})
    result = coordinator.validate_and_extract_output(plan, raw)
    assert result.raw_text == raw and not result.valid and result.validation_error
    assert result.clean_json_text is result.parsed_value is None
    assert not result.stripped_markdown_fence


def test_nested_types_required_closed_objects_array_bounds_and_enum():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    plan = coordinator.resolve_openai_chat(chat_schema({
        "type": "object", "required": ["entries"], "additionalProperties": False,
        "properties": {
            "entries": {
                "type": "array", "minItems": 1, "maxItems": 2,
                "items": {
                    "type": "object", "required": ["id", "label"], "additionalProperties": False,
                    "properties": {"id": {"type": "integer", "enum": [0, 2]}, "label": {"type": ["string", "null"]}},
                },
            },
        },
    }))
    for value in (
        {"entries": [{"id": 0, "label": None}]},
        {"entries": [{"id": 2.0, "label": "a"}, {"id": 0, "label": None}]},
    ):
        result = coordinator.validate_and_extract_output(plan, json.dumps(value))
        assert result.valid and result.parsed_value == value
    for value in (
        {}, {"entries": []}, {"entries": [{"id": 0, "label": None}] * 3},
        {"entries": [{"id": 0}]}, {"entries": [{"id": False, "label": None}]},
        {"entries": [{"id": 1, "label": None}]}, {"entries": [{"id": 2, "label": 0}]},
        {"entries": [{"id": 2, "label": "a", "extra": 5}]},
        {"entries": [{"id": 2, "label": None}], "extra": 0},
    ):
        result = coordinator.validate_and_extract_output(plan, json.dumps(value))
        assert not result.valid and result.parsed_value == value and result.validation_error
    result = coordinator.validate_and_extract_output(plan, '{"entries":[{"id":1,"label":null}]}')
    assert '$["entries"][0]["id"]' in result.validation_error


def test_numeric_bounds_apply_in_additional_properties_items_and_combinators():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    plan = coordinator.resolve_openai_chat(chat_schema({
        "type": "object",
        "additionalProperties": {"type": "array", "items": {
            "oneOf": [
                {"type": "number", "minimum": 0, "maximum": 2},
                {"type": "number", "minimum": 2, "maximum": 4},
            ],
            "anyOf": [{"type": "integer"}, {"const": 3.5}],
        }},
    }))
    for number, valid in ((0, True), (1, True), (2, False), (3.5, True), (4, True), (5, False), (0.5, False)):
        result = coordinator.validate_and_extract_output(plan, json.dumps({"extra": [number]}))
        assert result.valid is valid
    plan = coordinator.resolve_openai_chat(chat_schema({"minimum": 1}))
    assert coordinator.validate_and_extract_output(plan, 'true').valid
    assert not coordinator.validate_and_extract_output(plan, '0.99').valid


def test_const_and_enum_distinguish_booleans_and_numbers_at_any_depth():
    coordinator = ResponseFormatAndJSONCoordinatorV3()
    plan = coordinator.resolve_openai_chat(chat_schema({
        "const": {"z": [False], "a": 1},
        "enum": [{"a": 1.0, "z": [False]}],
    }))
    assert coordinator.validate_and_extract_output(plan, '{"a":1.0,"z":[false]}').valid
    assert not coordinator.validate_and_extract_output(plan, '{"a":1,"z":[0]}').valid


def test_counters_only_keep_counts_under_concurrent_validation():
    coordinator = ResponseFormatAndJSONCoordinatorV3()

    def process(index):
        plan = coordinator.resolve_openai_chat(chat_schema({"const": {"private-key": "private-value"}}))
        text = '{"private-key":"private-value"}' if index % 2 else 'not-json'
        return coordinator.validate_and_extract_output(plan, text)

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(process, range(64)))
    assert sum(item.valid for item in outcomes) == 32
    stats = coordinator.stats()
    assert stats["plans_resolved"] == stats["outputs_validated"] == 64
    assert stats["valid_outputs"] == stats["invalid_outputs"] == 32
    assert all(type(value) is int for value in stats.values())
    assert "private-" not in repr(coordinator.__dict__)
    stats["outputs_validated"] = -1
    assert coordinator.stats()["outputs_validated"] == 64


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "response_format_and_json_healer.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(formats.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_http_chat_and_responses_endpoints_strip_fences_and_reject_bad_schemas():
    import queue as std_queue
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app

    def fake_submit(prompt_tokens, **_kwargs):
        q: std_queue.Queue = std_queue.Queue()
        q.put({"content": '```json\n{"answer": 42}\n```'})
        q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 6})
        q.put(None)
        return "req_rf", q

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
    with TestClient(app) as client:
        ok = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "answer"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ans",
                        "strict": True,
                        "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
                    },
                },
            },
        )
        assert ok.status_code == 200
        assert ok.json()["choices"][0]["message"]["content"] == '{"answer": 42}'

        bad = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "answer"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "", "schema": {}}},
            },
        )
        assert bad.status_code == 400

        resp_ok = client.post(
            "/v1/responses",
            json={
                "input": "answer",
                "text": {"format": {"type": "json_object"}},
            },
        )
        assert resp_ok.status_code == 200
        assert resp_ok.json()["output"][0]["content"][0]["text"] == '{"answer": 42}'
