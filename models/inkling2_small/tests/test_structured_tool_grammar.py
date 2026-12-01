"""Tests for schema hints, accepted-token tracking, and point-mass blending."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from models.inkling2_small.serving.chat_format import CONTENT_TOOL_JSON, END_MESSAGE, MSG_MODEL
from models.inkling2_small.serving.prompt_lookup_drafter import (
    PLDProposal,
    leviathan_point_mass_verify_numpy,
)
from models.inkling2_small.serving.structured_tool_grammar import (
    IncrementalJSONToolFSMV3,
    ToolJumpForwardDrafterV3,
    blend_grammar_pld_dspark_batch,
    compile_tool_schemas,
)


START, TOOL, END = "[MSG_START]", "[TOOL_JSON]", "[MSG_END]"
MARKERS = dict(msg_start_marker=START, tool_json_marker=TOOL, msg_end_marker=END)
READ = {
    "name": "Read",
    "input_schema": {
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    },
}
ENVELOPE = '{"name":"Read","args":{'
PREFIX = ENVELOPE + '"path":'
HEADER = START + "Read" + TOOL


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(char) for char in text]

    def decode(self, token_ids):
        return "".join(END if token == 10_000 else chr(token) for token in token_ids)

    def get_vocab(self):
        return {END: 10_000}


def drafter(tokenizer=None, tools=(READ,)):
    return ToolJumpForwardDrafterV3(tokenizer or CharTokenizer(), tools, **MARKERS)


def observe(draft, text):
    draft.observe_accepted_tokens(draft.tokenizer.encode(text))


def proposal_text(draft, k=None):
    proposal = draft.propose_jump_forward(k)
    return draft.tokenizer.decode(list(proposal.tokens[:proposal.valid_len]))


def parse(text):
    fsm = IncrementalJSONToolFSMV3()
    for char in text:
        fsm.feed(char)
    return fsm


def test_openai_schema_compiles_types_and_singleton_enum():
    spec = {
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "properties": {"scope": {"type": ["string", "null"], "enum": ["repo"]}},
                "required": ["scope"],
            },
        },
    }
    schema = compile_tool_schemas([spec])["Lookup"]
    assert schema.name == "Lookup"
    assert schema.required_keys == ("scope",)
    assert schema.property_types == {"scope": ("string", "null")}
    assert schema.enum_values == {"scope": ("repo",)}
    assert schema.additional_properties is True
    assert schema.envelope_prefix == '{"name":"Lookup","args":{'
    assert schema.deterministic_first_key_prefix == '{"name":"Lookup","args":{"scope":"repo"'


def test_anthropic_required_keys_sorted_only_for_closed_all_required_schema():
    tool = {
        "name": 'T"é',
        "input_schema": {
            "properties": {"z": {"type": "integer"}, "a": {}},
            "required": ["z", "a"],
            "additionalProperties": False,
        },
    }
    schema = compile_tool_schemas([tool])[tool["name"]]
    envelope = '{"name":' + json.dumps(tool["name"]) + ',"args":{'
    assert schema.required_keys == ("z", "a")
    assert schema.property_types == {"z": ("integer",), "a": ()}
    assert schema.additional_properties is False
    assert schema.envelope_prefix == envelope
    assert schema.deterministic_first_key_prefix == envelope + '"a":'
    assert compile_tool_schemas([tool], strict_sorted_required_hint=False)[
        tool["name"]
    ].deterministic_first_key_prefix == envelope


@pytest.mark.parametrize("closed,required", [(False, []), (False, ["a", "b"]), (True, ["a"])])
def test_no_key_hint_for_ambiguous_first_key(closed, required):
    tool = {"name": "T", "input_schema": {
        "properties": {"a": {}, "b": {}},
        "required": required,
        "additionalProperties": not closed,
    }}
    schema = compile_tool_schemas([tool])["T"]
    assert schema.deterministic_first_key_prefix == schema.envelope_prefix


def test_single_closed_optional_property_can_be_hinted():
    tool = {"name": "T", "input_schema": {
        "properties": {'"optional': {"enum": [None]}}, "additionalProperties": False,
    }}
    schema = compile_tool_schemas([tool], strict_sorted_required_hint=False)["T"]
    assert schema.deterministic_first_key_prefix == schema.envelope_prefix + json.dumps('"optional') + ":null"


def test_no_tools_and_schema_less_tool():
    assert compile_tool_schemas(None) == {}
    schema = compile_tool_schemas([{"name": "Ping"}])["Ping"]
    assert schema.deterministic_first_key_prefix == '{"name":"Ping","args":{'
    assert schema.additional_properties


def test_fsm_tracks_only_direct_args_keys_and_decodes_escapes():
    fsm = IncrementalJSONToolFSMV3()
    first = r'{"ignored":{"lookalike":1},"name":"Read","args":{"path":'
    fsm.feed(first)
    assert fsm.depth == 2
    assert fsm.stack == ["{", "{"]
    assert fsm.seen_arg_keys == ["path"]
    assert fsm.current_key == "path"
    second = r'"/tmp","nested":[{"inner":"x"}],"empty":{}}}'
    fsm.feed(second)
    assert fsm.seen_arg_keys == ["path", "nested", "empty"]
    assert fsm.depth == 0
    assert fsm.raw_text == first + second
    assert fsm.validate_completed() == (True, [])


def test_fsm_keeps_string_and_escape_state_across_chunks():
    fsm = IncrementalJSONToolFSMV3()
    fsm.feed('{"name":"Read","args":{"code":"if (a) { b(); }' + "\\")
    assert fsm.in_string and fsm.escape and not fsm.is_complete_json
    fsm.feed('" still in string')
    assert fsm.in_string and not fsm.escape and not fsm.is_complete_json
    fsm.feed('"}}\r\n')
    assert not fsm.in_string and fsm.is_complete_json
    assert fsm.validate_completed() == (True, [])


@pytest.mark.parametrize("text", [
    '{"name":"Read",}',
    '{"args":{"a":01}}',
    '{"args":{"a":1e}}',
    '{"args":{"a":NaN}}',
    '{"args":{"a":true false}}',
    '{"args":{"a":[1,]}}',
    '{"args":{"a":[1}}',
    '{"args":{"a":"\\x"}}',
    '{"args":{"a":"\\u123x"}}',
    '{"args":{"a":"\n"}}',
    '{"args" {}}',
    '{"name":"Read","args":{}} extra',
    '[]',
])
def test_fsm_never_marks_invalid_json_complete(text):
    fsm = parse(text)
    assert fsm.syntax_error
    assert not fsm.is_complete_json
    assert not fsm.validate_completed()[0]


def test_fsm_valid_json_matches_stdlib_across_generated_chunks():
    rng = random.Random(0)
    values = [None, True, 0, -12.5e-10, "é\"\\", [], {}, [{"str": "}]"}, -1]]
    for _ in range(60):
        args = {f"k{i}": rng.choice(values) for i in range(rng.randrange(8))}
        text = json.dumps({"args": args, "name": "Read"}, ensure_ascii=rng.choice([True, False]))
        fsm = IncrementalJSONToolFSMV3()
        pos = 0
        while pos < len(text):
            end = pos + rng.randint(1, 8)
            fsm.feed(text[pos:end])
            pos = end
        assert fsm.is_complete_json and fsm.syntax_error is None
        assert fsm.seen_arg_keys == list(args)
        assert fsm.validate_completed() == (True, [])


def test_fsm_reset_drops_partial_and_invalid_state():
    fsm = parse('{"args":{"bad" x')
    assert fsm.syntax_error and fsm.seen_arg_keys
    fsm.reset()
    assert (fsm.raw_text, fsm.depth, fsm.current_key, fsm.seen_arg_keys) == ("", 0, None, [])
    assert not fsm.in_string and not fsm.escape and fsm.syntax_error is None
    fsm.feed('{"name":"Read","args":{}}')
    assert fsm.is_complete_json


@pytest.mark.parametrize("body,fragment", [
    ('{"name":"Read","args":{}}', "path"),
    ('{"name":"Read","args":{"path":7}}', "path"),
    ('{"name":"Read","args":{"path":"x","extra":4}}', "extra"),
    ('{"name":"Other","args":{"path":"x"}}', "name"),
    ('{"name":7,"args":{}}', "name"),
    ('{"name":"Read","args":[]}', "args"),
    ('{"name":"Read","args":{', ""),
])
def test_validation_reports_bad_envelope_or_schema(body, fragment):
    ok, errors = parse(body).validate_completed(compile_tool_schemas([READ])["Read"])
    assert not ok
    assert any(fragment in error for error in errors)


@pytest.mark.parametrize("kind,value,ok", [
    ("string", "x", True), ("string", None, False),
    ("integer", 3, True), ("integer", 3.0, False), ("integer", True, False),
    ("number", 3.5, True), ("number", 3, True), ("number", True, False),
    ("boolean", False, True), ("boolean", 0, False),
    ("array", [1], True), ("array", {}, False),
    ("object", {}, True), ("object", [], False),
    ("null", None, True), ("null", "null", False),
    (["string", "null"], None, True), (["string", "null"], 3, False),
])
def test_schema_checks_json_types(kind, value, ok):
    schema = compile_tool_schemas([{"name": "T", "input_schema": {
        "properties": {"key": {"type": kind}},
    }}])["T"]
    body = json.dumps({"name": "T", "args": {"key": value, "open": 1}})
    assert parse(body).validate_completed(schema)[0] is ok


@pytest.mark.parametrize("value,ok", [
    ({"n": [1.0]}, True), ({"n": [True]}, False), ("repo", True), ("other", False),
])
def test_enum_uses_json_equality_not_python_bool_integer_equality(value, ok):
    schema = compile_tool_schemas([{"name": "T", "input_schema": {
        "properties": {"scope": {"enum": [{"n": [1]}, "repo"]}},
    }}])["T"]
    body = json.dumps({"name": "T", "args": {"scope": value}})
    assert parse(body).validate_completed(schema)[0] is ok


def test_default_markers_are_the_chat_format_symbols():
    draft = ToolJumpForwardDrafterV3(CharTokenizer())
    assert (draft.msg_start_marker, draft.tool_json_marker, draft.msg_end_marker) == (
        MSG_MODEL, CONTENT_TOOL_JSON, END_MESSAGE,
    )


def test_read_jumps_forward_seven_tokens_at_a_time_and_tracks_stats():
    draft = drafter()
    for char in "ordinary text" + HEADER:
        observe(draft, char)
    for pos in range(0, len(PREFIX), 7):
        want = PREFIX[pos:pos + 7]
        proposal = draft.propose_jump_forward()
        assert proposal == PLDProposal(
            tokens=tuple(map(ord, want)) + (0,) * (7 - len(want)), matched_order=99,
            valid_len=len(want),
        )
        draft.observe_accepted_tokens(proposal.tokens[:proposal.valid_len])
    assert draft.propose_jump_forward() == PLDProposal((0,) * 7, 0, 0)
    observe(draft, '"/tmp/x"}}')
    end_proposal = draft.propose_jump_forward(3)
    assert end_proposal == PLDProposal((10_000, 0, 0), 99, 1)
    draft.observe_accepted_tokens(end_proposal.tokens[:end_proposal.valid_len])
    assert draft.propose_jump_forward().valid_len == 0
    assert draft.stats() == {
        "tool_invocations_seen": 1,
        "jump_forward_proposals": (len(PREFIX) + 6) // 7 + 1,
        "jump_forward_tokens_proposed": len(PREFIX) + 1,
        "schema_validations_ok": 1,
        "schema_validations_failed": 0,
    }


@pytest.mark.parametrize("body", [' {"name":"Read","args":{"path":"x"}}', (
    '{"name":"Read","args":{"alternate":0,"path":"x"}}'
)])
def test_divergence_cancels_prefix_without_interrupting_json(body):
    draft = drafter()
    observe(draft, HEADER)
    assert proposal_text(draft) == PREFIX[:7]
    mismatch = next(i for i, (actual, expected) in enumerate(zip(body, PREFIX))
                    if actual != expected)
    observe(draft, body[:mismatch + 1])
    assert draft.propose_jump_forward().valid_len == 0
    observe(draft, body[mismatch + 1:])
    assert draft.fsm.is_complete_json
    assert proposal_text(draft) == END


def test_closing_marker_not_proposed_for_braces_and_quotes_inside_code():
    draft = drafter(tools=())
    observe(draft, START + "Write" + TOOL + r'{"name":"Write","args":{"code":"if (a) { b(); } \"')
    assert draft.fsm.in_string
    assert draft.propose_jump_forward().valid_len == 0
    observe(draft, r'quoted\""}}')
    assert proposal_text(draft) == END
    observe(draft, END[:4])
    assert draft.propose_jump_forward().valid_len == 0
    observe(draft, END[4:])
    assert draft.propose_jump_forward().valid_len == 0


def test_multiple_turns_in_one_chunk_include_failed_schema_and_unknown_tool():
    draft = drafter()
    observe(draft, (
        START + "ordinary response" + END
        + HEADER + '{"name":"Read","args":{}}' + END
        + HEADER + '{"name":"Read","args":{"path":"f"}}' + END
        + START + 'U"x' + TOOL
    ))
    assert proposal_text(draft, 100) == '{"name":"U\\"x","args":{'
    assert draft.stats()["tool_invocations_seen"] == 3
    assert draft.stats()["schema_validations_ok"] == 1
    assert draft.stats()["schema_validations_failed"] == 1


def test_message_end_recognized_on_split_even_after_malformed_body():
    draft = drafter()
    observe(draft, HEADER + '{"bad":{]}')
    assert draft.fsm.syntax_error
    assert draft.propose_jump_forward().valid_len == 0
    observe(draft, END[:2])
    observe(draft, END[2:] + HEADER)
    assert draft.stats()["schema_validations_failed"] == 1
    assert proposal_text(draft) == PREFIX[:7]


def test_reset_forgets_partial_marker_and_starts_fresh():
    draft = drafter()
    observe(draft, HEADER + PREFIX[:4])
    draft.reset()
    observe(draft, "Read" + TOOL)
    assert draft.propose_jump_forward().valid_len == 0
    observe(draft, HEADER)
    assert proposal_text(draft) == PREFIX[:7]


def test_encoding_with_ids_and_decoding_that_defaults_to_skipping_special_tokens():
    class Tokenizer(CharTokenizer):
        def encode(self, text, add_special_tokens=False):
            ids = super().encode(text, add_special_tokens)
            return SimpleNamespace(ids=ids)

        def decode(self, token_ids, skip_special_tokens=True):
            if skip_special_tokens:
                token_ids = [token for token in token_ids if token != 10_000]
            return super().decode(token_ids)

    draft = drafter(Tokenizer())
    draft.observe_accepted_tokens(draft.tokenizer.encode(HEADER).ids)
    assert proposal_text(draft) == PREFIX[:7]
    draft.observe_accepted_tokens(draft.tokenizer.encode(PREFIX + '"x"}}').ids)
    end = draft.propose_jump_forward()
    draft.observe_accepted_tokens(end.tokens[:end.valid_len])
    assert draft.stats()["schema_validations_ok"] == 1


def test_no_end_marker_proposal_for_tokenizer_without_vocab():
    class Tokenizer:
        encode = CharTokenizer.encode
        decode = CharTokenizer.decode

    draft = drafter(Tokenizer())
    observe(draft, HEADER + PREFIX + '"x"}}')
    assert draft.fsm.is_complete_json
    assert draft.propose_jump_forward().valid_len == 0


def test_blend_prioritizes_each_position_and_preserves_inputs():
    base = np.arange(12).reshape(3, 4)
    q = np.full((3, 4), 0.25)
    grammar = [PLDProposal((20, 0, 0, 0), 99, 1),
               PLDProposal((21, 22, 0, 0), 99, 2), PLDProposal((0,) * 4, 0, 0)]
    pld = [PLDProposal((30, 31, 32, 0), 3, 3),
           PLDProposal((33, 0, 0, 0), 4, 1), PLDProposal((34,) * 4, 2, 4)]
    merged, merged_q, sources = blend_grammar_pld_dspark_batch(grammar, pld, base, q)
    np.testing.assert_array_equal(merged, [[20, 31, 32, 3], [21, 22, 6, 7], [8, 9, 10, 11]])
    np.testing.assert_array_equal(sources, [[2, 1, 1, 0], [2, 2, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(merged_q, np.where(sources != 0, 1.0, 0.25))
    np.testing.assert_array_equal(base, np.arange(12).reshape(3, 4))
    np.testing.assert_array_equal(q, np.full((3, 4), 0.25))


def test_blend_honors_min_order_and_clips_to_batch_width():
    base = np.array([[4, 5]])
    empty = [PLDProposal((), 0, 0)]
    pld = [PLDProposal((2, 3, 9), 2, 3)]
    merged, _, sources = blend_grammar_pld_dspark_batch(
        empty, pld, base, np.ones_like(base), min_pld_order=2,
    )
    np.testing.assert_array_equal(merged, [[2, 3]])
    np.testing.assert_array_equal(sources, [[1, 1]])


def test_blended_point_masses_verify_to_exact_paths():
    grammar = [PLDProposal((2, 0), 99, 1)] * 3
    pld = [PLDProposal((1, 0), 3, 2)] * 3
    base = np.ones((3, 2), dtype=int)
    merged, q, sources = blend_grammar_pld_dspark_batch(grammar, pld, base, base / 2)
    np.testing.assert_array_equal(q, np.ones((3, 2)))
    np.testing.assert_array_equal(sources, [[2, 1]] * 3)
    p = np.eye(3)[[[2, 0, 1], [2, 1, 0], [0, 2, 1]]]
    emitted, accepted = leviathan_point_mass_verify_numpy(p, merged, rng=2)
    np.testing.assert_array_equal(accepted, [2, 1, 0])
    np.testing.assert_array_equal(emitted, [[2, 0, 1], [2, 1, -1], [0, -1, -1]])


def test_blended_point_mass_verification_preserves_stochastic_target():
    batch = 6_000
    grammar = [PLDProposal((1,), 99, 1)] * batch
    pld = [PLDProposal((2,), 3, 1)] * batch
    base = np.zeros((batch, 1), dtype=int)
    merged, q, _ = blend_grammar_pld_dspark_batch(grammar, pld, base, base / 2)
    assert np.all(q == 1.0)
    target = np.array([[0.15, 0.35, 0.50], [0.10, 0.20, 0.70]])
    emitted, accepted = leviathan_point_mass_verify_numpy(
        np.broadcast_to(target, (batch, *target.shape)), merged, rng=13,
    )
    np.testing.assert_allclose(
        np.bincount(emitted[:, 0], minlength=3) / batch, target[0], atol=0.025,
    )
    bonus = emitted[accepted == 1, 1]
    np.testing.assert_allclose(
        np.bincount(bonus, minlength=3) / len(bonus), target[1], atol=0.035,
    )
