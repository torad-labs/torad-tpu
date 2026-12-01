import json
from pathlib import Path
import random
import shutil

import pytest

from models.inkling2_small.serving import structured_json_schema_sampler as sampler

parse = sampler.parse_openai_response_format
validate = sampler.validate_json_against_schema


def compile_schema(schema, *, strict=False):
    return parse({
        "type": "json_schema",
        "json_schema": {"name": "assessment", "schema": schema, "strict": strict},
    })


class CharTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(map(chr, ids))


def drafter(schema, *, draft_k=64):
    return sampler.ResponseFormatJumpDrafterV3(CharTokenizer(), schema, draft_k=draft_k)


def proposed(draft):
    return CharTokenizer().decode(draft.propose_jump_forward())


def test_compile_openai_modes_and_preserve_declared_property_order():
    assert parse(None) is None
    assert parse({"type": "text"}) is None
    obj = parse({"type": "json_object"})
    assert obj.mode == "json_object"
    assert validate('{"free": [0, false]}', obj).valid
    assert not validate("[]", obj).valid

    raw = {
        "type": "object",
        "properties": {"verdict": {"type": "string"}, "score": {"type": "integer"}},
        "required": ["score", "verdict"],
    }
    schema = compile_schema(raw, strict=True)
    assert schema.mode == "json_schema"
    assert schema.strict
    assert tuple(schema.properties) == ("verdict", "score")
    assert schema.deterministic_key_openings == ('{"verdict":', ',"score":')
    assert schema.additional_properties is False
    raw["properties"]["score"]["type"] = "string"
    assert validate('{"verdict": "pass", "score": 5}', schema).valid


def test_nested_objects_arrays_unions_and_typed_constants():
    schema = compile_schema({
        "type": "object", "required": ["records"],
        "properties": {
            "records": {
                "type": "array", "minItems": 1, "maxItems": 2,
                "items": {
                    "type": "object", "required": ["code", "value"],
                    "properties": {
                        "code": {"const": {"accepted": True}},
                        "value": {
                            "anyOf": [
                                {"type": ["string", "null"]},
                                {"type": "integer", "enum": [5, 7]},
                            ],
                        },
                    },
                },
            },
        },
    }, strict=True)
    good = {"records": [{"code": {"accepted": True}, "value": None},
                        {"code": {"accepted": True}, "value": 7}]}
    assert validate(json.dumps(good), schema).parsed_value == good
    assert validate(json.dumps(good), schema).valid
    for value in (
        {"records": []},
        {"records": good["records"] * 2},
        {"records": [{"code": {"accepted": 1}, "value": 7}]},
        {"records": [{"code": {"accepted": True}, "value": 4}]},
        {"records": [{"value": 5}]},
        {"records": [{"code": {"accepted": True}, "value": 7, "extra": 0}]},
    ):
        verdict = validate(json.dumps(value), schema)
        assert not verdict.valid and verdict.errors
        assert verdict.parsed_value == value


def test_oneof_requires_exactly_one_matching_branch_and_additional_property_schema():
    schema = compile_schema({"oneOf": [{"type": "number"}, {"type": "integer"}]})
    assert validate("1.25", schema).valid
    assert not validate("1", schema).valid
    assert not validate("null", schema).valid

    extras = compile_schema({"type": "object", "additionalProperties": {"type": "boolean"}})
    assert validate('{"extra": true}', extras).valid
    assert not validate('{"extra": 1}', extras).valid


@pytest.mark.parametrize("kind,text,valid", [
    ("integer", "true", False),
    ("integer", "1.25", False),
    ("integer", "315", True),
    ("number", "false", False),
    ("number", "NaN", False),
    ("number", "Infinity", False),
    ("number", "-Infinity", False),
    ("number", "1e999", False),
    ("boolean", "true", True),
    ("boolean", "1", False),
    ("null", "null", True),
])
def test_primitive_types_distinguish_booleans_and_reject_nonfinite_numbers(kind, text, valid):
    assert validate(text, compile_schema({"type": kind})).valid is valid


def test_enum_literals_distinguish_json_numbers_and_booleans_recursively():
    schema = compile_schema({"enum": [[False, {"x": 1}], 4]})
    assert validate('[false, {"x": 1}]', schema).valid
    assert not validate('[0, {"x": 1}]', schema).valid
    assert not validate('[false, {"x": true}]', schema).valid


def test_only_a_surrounding_markdown_fence_is_recoverable():
    schema = parse({"type": "json_object"})
    fenced = '  ```json\n{"value": 4}\n```\n'
    verdict = validate(fenced, schema)
    assert verdict.valid and verdict.stripped_markdown_fence
    assert verdict.parsed_value == {"value": 4}
    assert not validate(fenced, schema, allow_markdown_fence_strip=False).valid
    assert not validate(fenced + "prose", schema).valid
    assert not validate('{"a": 0}{"b": 1}', schema).valid
    assert not validate('{"a": 0, "a": 1}', schema).valid
    assert not validate('{"a": 1e9999}', schema).valid


def test_jump_prefix_progresses_through_fixed_keys_and_singleton_values():
    schema = compile_schema({
        "type": "object",
        "properties": {
            "verdict": {"enum": ["a\\b"]},
            "score": {"const": 9},
        },
        "required": ["verdict", "score"],
    }, strict=True)
    draft = drafter(schema)
    assert proposed(draft) == '{"verdict":'
    draft.observe_content_text('{"ver')
    assert proposed(draft) == 'dict":'
    draft.observe_content_text('dict":')
    assert proposed(draft) == json.dumps("a\\b")
    draft.observe_content_text(json.dumps("a\\b")[:-1])
    assert proposed(draft) == '","score":'
    draft.observe_content_text('"')
    assert proposed(draft) == ',"score":'
    draft.observe_content_tokens(CharTokenizer().encode(',"score":'))
    assert proposed(draft) == "9"
    draft.observe_content_text("9")
    assert proposed(draft) == "}"
    draft.observe_content_text("}")
    assert draft.is_complete_root_json()
    assert draft.propose_jump_forward() == ()
    assert draft.finalize_and_validate().valid


@pytest.mark.parametrize("wrong", ['"fail"', 'true', '43'])
def test_committing_a_wrong_scalar_stops_schema_drafts(wrong):
    schema = compile_schema({
        "type": "object",
        "properties": {"verdict": {"enum": ["pass"]}, "score": {"const": 1}},
        "required": ["verdict", "score"],
    }, strict=True)
    draft = drafter(schema)
    draft.observe_content_text('{"verdict":' + wrong + " ")
    assert proposed(draft) == ""
    draft.observe_content_text(',"score":1}')
    assert not draft.finalize_and_validate().valid


def test_jump_length_limit_and_no_guessing_optional_keys_or_unconstrained_values():
    schema = compile_schema({
        "type": "object",
        "properties": {"required": {"type": "string"}, "optional": {"type": "null"}},
        "required": ["required"],
    }, strict=True)
    draft = drafter(schema, draft_k=2)
    assert proposed(draft) == "{"
    draft.observe_content_text('{"required":"partial')
    assert not draft.is_complete_root_json()
    assert proposed(draft) == ""
    draft.observe_content_text('"')
    assert proposed(draft) == ""  # Either an optional key or a close is legal.
    draft.observe_content_text("}")
    assert draft.finalize_and_validate().valid

    singleton = drafter(compile_schema({"const": [1, {"α": True}]}), draft_k=3)
    text = json.dumps([1, {"α": True}], ensure_ascii=True, separators=(",", ":"))
    assert proposed(singleton) == text[:3]
    singleton.observe_content_text(text[:3])
    assert proposed(singleton) == text[3:6]


def test_strict_drafting_accepts_valid_keys_seen_out_of_declaration_order():
    draft = drafter(compile_schema({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}},
        "required": ["a", "b"],
    }, strict=True))
    draft.observe_content_text('{"b":true')
    assert proposed(draft) == ',"a":'
    draft.observe_content_text(',"a":2}')
    assert draft.is_complete_root_json() and draft.finalize_and_validate().valid


def test_incremental_parser_matches_json_completion_across_arbitrary_chunk_splits():
    rng = random.Random(209)
    schema = parse({"type": "json_object"})
    for _ in range(30):
        value = {"key": [rng.randrange(-1000, 1000), r'a\b"}[]', {"face": "é😀"}, False, None]}
        text = json.dumps(value, ensure_ascii=bool(rng.randrange(2)))
        draft = drafter(schema)
        offset = 0
        while offset < len(text):
            end = min(len(text), offset + rng.randrange(1, 6))
            draft.observe_content_text(text[offset:end])
            assert draft.is_complete_root_json() == (end == len(text))
            offset = end
        assert draft.finalize_and_validate().parsed_value == value
        draft.observe_content_text(" and more")
        assert not draft.is_complete_root_json()
        assert not draft.finalize_and_validate().valid


def test_lexical_errors_do_not_report_a_complete_root():
    for text in ('{"x":[1,]}', '{"x":"\\q"}', '{"x":1e}', '{"x":truth}', '{"x":01}'):
        draft = drafter(parse({"type": "json_object"}))
        draft.observe_content_text(text)
        assert not draft.is_complete_root_json(), text
        assert draft.propose_jump_forward() == ()
        assert not draft.finalize_and_validate().valid


def test_scalar_and_array_roots_use_the_same_completion_contract():
    draft = drafter(compile_schema({"type": "boolean"}))
    draft.observe_content_text("tr")
    assert not draft.is_complete_root_json()
    draft.observe_content_text("ue")
    assert draft.is_complete_root_json()
    assert draft.finalize_and_validate().valid

    draft = drafter(compile_schema({"type": "number"}))
    draft.observe_content_text("1")
    assert not draft.is_complete_root_json()  # A digit alone could grow into 1.5.
    draft.observe_content_text(".5 ")
    assert draft.is_complete_root_json()
    assert draft.finalize_and_validate().parsed_value == 1.5

    draft = drafter(compile_schema({"type": "array", "items": {"type": "string"}}))
    draft.observe_content_text('["not a closing bracket: ]"]')
    assert draft.is_complete_root_json()
    assert draft.finalize_and_validate().valid


def test_token_observation_keeps_split_utf8_bytes_together():
    class ByteTokenizer:
        def encode(self, text, *, add_special_tokens=False):
            return list(text.encode())

        def decode(self, tokens):
            return bytes(tokens).decode(errors="replace")

    draft = sampler.ResponseFormatJumpDrafterV3(ByteTokenizer(), parse({"type": "json_object"}))
    for value in '{"text":"😀雪"}'.encode():
        draft.observe_content_tokens([value])
    assert draft.is_complete_root_json()
    assert draft.finalize_and_validate().parsed_value == {"text": "😀雪"}


def test_final_validation_retains_markdown_recovery_but_does_not_draft_prose():
    draft = drafter(parse({"type": "json_object"}))
    draft.observe_content_text('```json\n{"x":1}\n```')
    assert not draft.is_complete_root_json()
    assert draft.propose_jump_forward() == ()
    assert draft.finalize_and_validate().stripped_markdown_fence
    assert draft.finalize_and_validate().valid


def test_cython_translates_schema_sampler_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(sampler.__file__).name
    shutil.copyfile(sampler.__file__, source)
    cythonize(
        [Extension("_structured_json_schema_sampler_test", [str(source)])],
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
