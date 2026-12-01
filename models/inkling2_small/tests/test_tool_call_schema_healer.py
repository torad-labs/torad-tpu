"""Exercise syntax-only repairs, strict tools, and value-free audit codes."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import tool_call_schema_healer as healer


def definition(schema=None, *, name="edit", strict=False):
    if schema is None:
        schema = {
            "type": "object",
            "properties": {"path": {"type": "string"}, "line": {"type": "integer"}},
            "required": ["path", "line"],
            "additionalProperties": False,
        }
    return {"type": "function", "function": {"name": name, "parameters": schema, "strict": strict}}


def call(arguments, *, name="edit"):
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}


def validate(args, *, schema=None, strict=False, allow=True):
    instance = healer.DeterministicToolCallHealerV3()
    tool_call = call(args)
    compiled = instance.compile_tools([definition(schema, strict=strict)])
    result, audit = instance.validate_and_heal_call(
        tool_call, compiled, allow_non_strict_syntactic_repair=allow
    )
    return tool_call, result, audit


def test_valid_arguments_are_preserved_exactly_and_returned_call_is_detached():
    original, returned, audit = validate('  { "line" : 2, "path" : "file.txt" }  ', strict=True)
    assert audit == healer.ToolCallAuditOutcome(
        "call_1", "edit", "valid", True, original["function"]["arguments"], None,
    )
    assert returned == original and returned is not original
    returned["function"]["arguments"] = "changed"
    assert original["function"]["arguments"].endswith("  ")


def test_non_strict_repair_escapes_only_raw_string_controls_and_removes_only_trailing_commas():
    payload = '{"code":"a\nb\r\t' + r'\"quoted\" \\n literal comma,}", "edits":[1, 2, ],}'
    schema = {
        "type": "object",
        "properties": {"code": {"type": "string"}, "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["code", "edits"],
        "additionalProperties": False,
    }

    original, returned, audit = validate(payload, schema=schema)

    assert audit.status == "repaired_syntactic" and audit.error_code is None
    assert original["function"]["arguments"] == payload
    assert audit.arguments_json == returned["function"]["arguments"]
    assert audit.arguments_json == r'{"code":"a\nb\r\t\"quoted\" \\n literal comma,}","edits":[1,2]}'
    assert json.loads(audit.arguments_json) == {
        "code": 'a\nb\r\t"quoted" \\n literal comma,}', "edits": [1, 2],
    }


@pytest.mark.parametrize("options", [{"strict": True}, {"allow": False}])
def test_strict_or_opted_out_calls_are_not_changed(options):
    malformed = '{"line":2,"path":"contains\na newline",}'
    original, returned, audit = validate(malformed, **options)
    assert audit.status == "invalid_json"
    assert original == returned and audit.arguments_json == malformed


@pytest.mark.parametrize(
    ("malformed", "code"),
    [
        ('{"path":"unterminated', "unterminated_string"),
        ('{"path":"ok","line":1 2,}', "invalid_json"),
        ('{"path":"ok","line":1,,}', "invalid_json"),
        ("{,}", "invalid_json"),
        ("[,]", "invalid_json"),
        ('{"path":"bad\\\n","line":1,}', "invalid_json"),
        ('{"path":"ok","line":2', "invalid_json"),
        ('{"path":"ok","line":NaN,}', "non_finite_number"),
        ('{"path":"ok","line":-Infinity}', "non_finite_number"),
        ('{"path":"ok","line":1e9999,}', "non_finite_number"),
        ('{"path":"ok","path":"private-key","line":2,}', "duplicate_property"),
    ],
)
def test_unrepairable_or_ambiguous_text_is_never_guessed(malformed, code):
    original, returned, audit = validate(malformed)
    assert audit.status == "invalid_json" and audit.error_code == code
    assert original == returned and audit.arguments_json == malformed


def test_repair_never_coerces_strings_to_integers_and_preserves_precise_number_text():
    original, returned, audit = validate('{"path":"ok","line":"42",}')
    assert returned == original and audit.status == "schema_mismatch"
    assert audit.error_code == "type_mismatch:line"

    number = "1.12345678901234567890123456789"
    _, returned, audit = validate(
        '{"num":' + number + ',}', schema={"properties": {"num": {"type": "number"}}},
    )
    assert audit.status == "repaired_syntactic"
    assert returned["function"]["arguments"] == '{"num":' + number + '}'


def test_required_nested_and_additional_properties_follow_the_declared_schema():
    _, _, audit = validate('{"line":2}')
    assert audit.error_code == "missing_required_property:path"

    _, _, audit = validate('{"path":"ok","line":true}')
    assert audit.error_code == "type_mismatch:line"

    schema = {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["line"],
                    "properties": {"line": {"type": ["integer", "null"]}},
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": {"type": "boolean"},
    }
    _, _, audit = validate('{"edits":[{"line":null},{"line":true}]}', schema=schema)
    assert audit.error_code == "type_mismatch:edits[1].line"
    _, _, audit = validate(
        '{"edits":[{"line":null}],"potentially_private_unknown_name":"never echo this"}', schema=schema
    )
    assert audit.error_code == "type_mismatch:*"
    _, _, audit = validate('{"edits":[{"line":3.0}],"debug":false}', schema=schema)
    assert audit.status == "valid"  # JSON Schema integers include exact integral decimals.


def test_enum_is_type_sensitive_and_branch_cardinality_matches_json_schema():
    schema = {
        "type": "object",
        "properties": {
            "option": {"anyOf": [{"type": "null"}, {"enum": [{"enabled": 1}]}]},
            "value": {"oneOf": [{"type": "number"}, {"type": "integer"}]},
        },
    }
    _, _, audit = validate('{"option":{"enabled":true}}', schema=schema)
    assert audit.error_code == "any_of_mismatch:option"
    _, _, audit = validate('{"option":null,"value":1}', schema=schema)
    assert audit.error_code == "one_of_mismatch:value"
    _, _, audit = validate('{"option":{"enabled":1},"value":1.5,}', schema=schema)
    assert audit.status == "repaired_syntactic"


def test_flat_declarations_and_calls_and_unknown_tools_keep_their_wire_shape():
    instance = healer.DeterministicToolCallHealerV3()
    tools = [
        definition(name="openai"),
        {"type": "function", "name": "responses", "parameters": {"type": "object"}, "strict": True},
        {"name": "anthropic", "input_schema": {"type": "object", "required": ["path"]}},
    ]
    calls = [
        call('{"path":"ok","line":2,}', name="openai"),
        {"type": "function_call", "id": "item", "call_id": "invoke", "name": "responses", "arguments": " { } "},
        {"id": "other", "name": "anthropic", "arguments": '{"path":"ok",}'},
        call('{"private":"do not echo"}', name="unknown"),
    ]
    snapshot = deepcopy(calls)

    results, audits = instance.validate_and_heal_batch(calls, tools)

    assert calls == snapshot
    assert [audit.status for audit in audits] == ["repaired_syntactic", "valid", "repaired_syntactic", "unknown_tool"]
    assert audits[1].call_id == "invoke" and audits[1].strict
    assert results[1] == calls[1] and results[2]["arguments"] == '{"path":"ok"}'
    assert results[3] == calls[3]
    assert instance.stats() == {
        "valid": 1, "repaired_syntactic": 2, "unknown_tool": 1, "invalid_json": 0, "schema_mismatch": 0,
    }


def test_unsupported_schema_constraints_fail_closed_instead_of_approving_a_repair():
    schema = {"type": "object", "properties": {"path": {"type": "string", "pattern": "^safe/"}}}
    original, returned, audit = validate('{"path":"elsewhere",}', schema=schema)
    assert returned == original and audit.status == "schema_mismatch"
    assert audit.error_code == "unsupported_schema"


def test_audits_do_not_disclose_unexpected_property_names_or_argument_values():
    _, _, audit = validate('{"path":"ok","line":1,"secret@email.example":"secret value"}')
    assert audit.status == "schema_mismatch"
    assert audit.error_code == "unexpected_property:$"


def test_counter_updates_are_atomic_under_concurrent_validation():
    instance = healer.DeterministicToolCallHealerV3()
    tools = instance.compile_tools([definition()])
    inputs = ['{"path":"ok","line":0}', '{"path":"ok","line":0,}', '{"path":"private","line":true}'] * 75
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda text: instance.validate_and_heal_call(call(text), tools), inputs))
    assert instance.stats() == {
        "valid": 75, "repaired_syntactic": 75, "schema_mismatch": 75, "unknown_tool": 0, "invalid_json": 0,
    }


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(healer.__file__).name
    shutil.copyfile(healer.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
