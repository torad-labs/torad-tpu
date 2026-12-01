"""Exercise local count-token formatting and cache behavior at the encoder boundary."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import anthropic_count_tokens_endpoint as counts
from models.inkling2_small.serving.chat_format import render_inkling2_prompt


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def _request(content="hello", **options):
    return {"messages": [{"role": "user", "content": content}], **options}


_TOOL = {
    "name": "read_note",
    "description": "Read a note",
    "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
}
_FULL_REQUEST = {
    "model": "inkling",
    "system": [{"type": "text", "text": "Read a private note."}, {"type": "text", "text": "Use JSON."}],
    "messages": [
        {"role": "user", "content": "What is in the note?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Find the note.", "signature": "not rendered"},
            {"type": "redacted_thinking", "data": "not rendered either"},
            {"type": "tool_use", "id": "call-note", "name": "read_note", "input": {"name": "café"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call-note",
             "content": [{"type": "text", "text": "line A"}, {"type": "text", "text": "line 🧪"}]},
            {"type": "text", "text": "Give me a short summary."},
        ]},
    ],
    "tools": [_TOOL],
    "thinking": {"type": "enabled", "budget_tokens": 4096},
}
_EXPECTED_MESSAGES = [
    {"role": "system", "content": "Read a private note.\nUse JSON."},
    {"role": "user", "content": "What is in the note?"},
    {"role": "assistant", "content": "", "reasoning_content": "Find the note.", "tool_calls": [
        {"id": "call-note", "type": "function",
         "function": {"name": "read_note", "arguments": '{"name": "café"}'}},
    ]},
    {"role": "tool", "tool_call_id": "call-note", "content": "line A\nline 🧪"},
    {"role": "user", "content": "Give me a short summary."},
]
_EXPECTED_TOOLS = [{"type": "function", "function": {
    "name": _TOOL["name"], "description": _TOOL["description"], "parameters": _TOOL["input_schema"],
}}]


def _never_encode(*args):
    pytest.fail("must not tokenize this request")


def test_normalization_preserves_visible_text_thinking_and_tool_round_trip():
    supplied = deepcopy(_FULL_REQUEST)
    planner = counts.AnthropicCountTokensPlannerV3()
    assert planner.normalize_count_tokens_body(supplied) == (_EXPECTED_MESSAGES, _EXPECTED_TOOLS, "medium")
    assert counts.normalize_count_tokens_body(supplied) == (_EXPECTED_MESSAGES, _EXPECTED_TOOLS, "medium")
    assert supplied == _FULL_REQUEST
    rendered = render_inkling2_prompt(_EXPECTED_MESSAGES, tools=_EXPECTED_TOOLS, reasoning_effort="medium")
    assert '<|message_tool|>read_note<|content_text|>line A\nline 🧪' in rendered
    assert "not rendered" not in rendered


@pytest.mark.parametrize(("body", "expected"), [
    ({}, None),
    ({"thinking": {"type": "disabled"}}, "none"),
    ({"thinking": {"type": "adaptive"}}, "high"),
    ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "low"),
    ({"thinking": {"type": "enabled", "budget_tokens": 2049}}, "medium"),
    ({"thinking": {"type": "enabled", "budget_tokens": 8192}}, "medium"),
    ({"thinking": {"type": "enabled", "budget_tokens": 8193}}, "high"),
    ({"thinking": {"type": "enabled", "budget_tokens": 24_576}}, "high"),
    ({"thinking": {"type": "enabled", "budget_tokens": 24_577}}, "max"),
    ({"thinking": {"effort": " XHIGH "}}, "xhigh"),
    ({"thinking": {"type": "disabled"}, "reasoning_effort": "medium"}, "medium"),
])
def test_reasoning_effort_agrees_with_inference(body, expected):
    assert counts.normalize_count_tokens_body(_request(**body))[2] == expected


def test_result_matches_strict_anthropic_shape_and_recomputes_policy_on_hit():
    planner = counts.AnthropicCountTokensPlannerV3()
    body = _request()
    first = planner.count_tokens(body, encode_fn=lambda *args: 80, max_context=100,
                                 advertised_context=100, compaction_warn_ratio=0.80)
    assert first.to_anthropic_response() == {"input_tokens": 80}
    assert first.to_extended_headers() == {
        "X-Torad-Remaining-Context-Tokens": "20",
        "X-Torad-Recommend-Compaction": "true",
        "X-Torad-Count-Cache": "MISS",
    }
    assert not first.exceeds_context
    with pytest.raises(FrozenInstanceError):
        first.input_tokens = 1

    hit = planner.count_tokens(body, encode_fn=_never_encode, advertised_context=95,
                               max_context=80, compaction_warn_ratio=0.90)
    assert hit.input_tokens == 80 and hit.cache_hit and hit.exceeds_context
    assert hit.to_extended_headers() == {
        "X-Torad-Remaining-Context-Tokens": "15",
        "X-Torad-Recommend-Compaction": "false",
        "X-Torad-Count-Cache": "HIT",
    }
    over = planner.count_tokens(body, encode_fn=_never_encode, advertised_context=40, max_context=80)
    assert over.remaining_context_tokens == 0 and over.recommend_compaction


def test_digest_reuses_equivalent_wire_shapes_but_separates_model_and_visible_edits():
    planner = counts.AnthropicCountTokensPlannerV3()
    seen = []

    def encode(messages, tools, effort):
        seen.append(render_inkling2_prompt(messages, tools=tools, reasoning_effort=effort))
        return 73

    first = planner.count_tokens(deepcopy(_FULL_REQUEST), encode_fn=encode)
    equivalent = deepcopy(_FULL_REQUEST)
    equivalent["system"] = "Read a private note.\nUse JSON."
    equivalent["tools"] = deepcopy(_EXPECTED_TOOLS)
    equivalent["tools"][0]["function"]["parameters"] = {"properties": {"name": {"type": "string"}}, "type": "object"}
    equivalent["tools"][0]["cache_control"] = {"type": "ephemeral"}
    equivalent["messages"][2]["content"][0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    equivalent["messages"][1]["content"][0]["signature"] = "changed but not visible"
    equivalent["thinking"] = {"effort": "medium"}
    equivalent.update({"metadata": {"user_id": "never retained"}, "max_tokens": 256})
    hit = planner.count_tokens(equivalent, encode_fn=_never_encode)
    assert first.input_tokens == hit.input_tokens == 73 and hit.cache_hit
    assert not planner.count_tokens({**equivalent, "model": "inkling-other"}, encode_fn=encode).cache_hit
    assert not planner.count_tokens({**equivalent, "system": "New instructions"}, encode_fn=encode).cache_hit
    assert not planner.count_tokens({**equivalent, "thinking": {"effort": "low"}}, encode_fn=encode).cache_hit
    assert len(seen) == 4


def test_tool_argument_order_is_not_a_false_cache_hit():
    planner = counts.AnthropicCountTokensPlannerV3()
    source = deepcopy(_FULL_REQUEST)
    same = deepcopy(source)
    source["messages"][1]["content"][2]["input"] = {"a": 123, "b": "run"}
    same["messages"][1]["content"][2]["input"] = {"b": "run", "a": 123}

    def encode(messages, tools, effort):
        prompt = render_inkling2_prompt(messages, tools=tools, reasoning_effort=effort)
        return 19 if '"args":{"a":123,"b":"run"}' in prompt else 23

    assert planner.count_tokens(source, encode_fn=encode).input_tokens == 19
    second = planner.count_tokens(same, encode_fn=encode)
    assert not second.cache_hit and second.input_tokens == 23


def test_lru_touch_keeps_mru_and_stores_only_opaque_digests_with_counts_and_expiry():
    clock = Clock()
    planner = counts.AnthropicCountTokensPlannerV3(max_entries=2, ttl_seconds=30, clock=clock)

    def count(value):
        return planner.count_tokens(_request(value), encode_fn=lambda *args: len(value))

    assert not count("synthetic private note").cache_hit
    assert not count("evicted").cache_hit
    assert count("synthetic private note").cache_hit
    assert not count("third").cache_hit
    assert count("synthetic private note").cache_hit
    assert not count("evicted").cache_hit
    assert planner.stats() == {"cached_entries": 2, "hits": 2, "misses": 4, "evictions": 2, "expired": 0}
    # Privacy is a storage invariant: verify the complete entry shape, not repr redaction.
    assert all(type(key) is bytes and len(key) == 32 and type(value) is tuple
               and len(value) == 2 and type(value[0]) is int and value[1] == 30
               for key, value in planner._cache.items())
    assert b"private note" not in repr(planner._cache).encode()


def test_ttl_expires_at_the_boundary_and_is_not_extended_by_a_hit():
    clock = Clock()
    planner = counts.AnthropicCountTokensPlannerV3(ttl_seconds=5, clock=clock)
    body = _request()
    assert planner.count_tokens(body, encode_fn=lambda *args: 19).input_tokens == 19
    clock.now = 4.999
    assert planner.count_tokens(body, encode_fn=_never_encode).cache_hit
    clock.now = 5.0
    fresh = planner.count_tokens(body, encode_fn=lambda *args: 20)
    assert not fresh.cache_hit and fresh.input_tokens == 20
    assert planner.stats()["expired"] == 1


def test_expired_mru_does_not_evict_a_newer_live_entry():
    clock = Clock()
    planner = counts.AnthropicCountTokensPlannerV3(max_entries=2, ttl_seconds=5, clock=clock)
    planner.count_tokens(_request("older"), encode_fn=lambda *args: 10)
    clock.now = 2
    planner.count_tokens(_request("live"), encode_fn=lambda *args: 11)
    assert planner.count_tokens(_request("older"), encode_fn=_never_encode).cache_hit
    clock.now = 5
    planner.count_tokens(_request("new"), encode_fn=lambda *args: 12)
    assert planner.count_tokens(_request("live"), encode_fn=_never_encode).input_tokens == 11
    assert planner.stats()["expired"] == 1 and planner.stats()["evictions"] == 0


@pytest.mark.parametrize("options", [{"max_entries": 0}, {"ttl_seconds": 0}])
def test_zero_capacity_or_ttl_disables_caching(options):
    planner = counts.AnthropicCountTokensPlannerV3(**options)
    for wanted in (3, 4):
        result = planner.count_tokens(_request(), encode_fn=lambda *args: wanted)
        assert result.input_tokens == wanted and not result.cache_hit
    assert planner.stats()["cached_entries"] == 0


@pytest.mark.parametrize("body", [
    {}, {"messages": []}, {"messages": "not a list"}, {"messages": [None]},
    {"messages": [{"role": "system", "content": "wrong slot"}]},
    {"messages": [{"role": "user"}]}, _request(42),
    _request([{"type": "text", "text": 1}]),
    _request([{"type": "tool_result", "content": "missing link"}]),
    _request([{"type": "image", "source": {"type": "base64", "data": "ab"}}]),
    _request(system=[{"type": "image", "text": "not a system block"}]), _request(system=17),
    _request(tools=[{"name": "read", "input_schema": "invalid"}]), _request(tools=[{"type": "function"}]),
    _request(thinking="adaptive"), _request(thinking={"type": "enabled"}),
    _request(thinking={"type": "enabled", "budget_tokens": True}), _request(thinking={"effort": "bogus"}),
    _request(model=[]),
])
def test_malformed_bodies_cannot_populate_the_cache_or_reach_the_encoder(body):
    planner = counts.AnthropicCountTokensPlannerV3()
    with pytest.raises(ValueError):
        planner.count_tokens(body, encode_fn=_never_encode)
    assert planner.stats() == {"cached_entries": 0, "hits": 0, "misses": 0, "evictions": 0, "expired": 0}


def test_failed_or_invalid_encoder_results_never_enter_cache():
    planner = counts.AnthropicCountTokensPlannerV3()
    body = _request()

    def fail(*args):
        raise RuntimeError("encoder failed")

    with pytest.raises(RuntimeError, match="encoder failed"):
        planner.count_tokens(body, encode_fn=fail)
    for invalid in (-4, True, 3.14):
        with pytest.raises(ValueError, match="encoder"):
            planner.count_tokens(body, encode_fn=lambda *args: invalid)
    assert planner.stats()["cached_entries"] == 0
    assert planner.count_tokens(body, encode_fn=lambda *args: 17).input_tokens == 17


def test_concurrent_hits_do_not_lose_lru_or_statistics():
    planner = counts.AnthropicCountTokensPlannerV3()
    body = _request()
    planner.count_tokens(body, encode_fn=lambda *args: 20)
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(lambda _: planner.count_tokens(body, encode_fn=_never_encode), range(128)))
    assert all(value.cache_hit and value.input_tokens == 20 for value in results)
    assert planner.stats() == {"cached_entries": 1, "hits": 128, "misses": 1, "evictions": 0, "expired": 0}


def test_exact_count_against_the_published_inkling_bpe():
    path = os.environ.get("INKLING_TEST_TOKENIZER")
    if not path:
        pytest.skip("set INKLING_TEST_TOKENIZER to the published tokenizer.json")
    tokenizer = pytest.importorskip("tokenizers").Tokenizer.from_file(path)
    expected = render_inkling2_prompt(_EXPECTED_MESSAGES, tools=_EXPECTED_TOOLS, reasoning_effort="medium")
    want = len(tokenizer.encode(expected, add_special_tokens=False).ids)
    planner = counts.AnthropicCountTokensPlannerV3()

    def encode(messages, tools, effort):
        prompt = render_inkling2_prompt(messages, tools=tools, reasoning_effort=effort)
        return len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    first = planner.count_tokens(_FULL_REQUEST, encode_fn=encode)
    hit = planner.count_tokens(_FULL_REQUEST, encode_fn=_never_encode)
    assert want > 0 and first.input_tokens == hit.input_tokens == want and hit.cache_hit


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "anthropic_count_tokens_endpoint.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(counts.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
