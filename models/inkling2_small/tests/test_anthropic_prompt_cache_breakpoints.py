from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil

import pytest

from models.inkling2_small.serving import anthropic_prompt_cache_breakpoints as cache

Planner = cache.AnthropicCacheBreakpointPlannerV3
TokenPlan = cache.ResolvedBreakpointTokenPlanV3
Usage = cache.AnthropicCacheUsageBreakdownV3

SHORT = {"type": "ephemeral"}
LONG = {"type": "ephemeral", "ttl": "1h"}


def test_extracts_marked_prefixes_in_wire_order_and_does_not_change_request():
    planner = Planner()
    body = {
        "tools": [{"name": "first", "cache_control": SHORT}, {"name": "later"}],
        "system": [
            {"type": "text", "text": "Initial", "cache_control": LONG},
            {"type": "text", "text": "Next"},
        ],
        "messages": [
            {"role": "user", "cache_control": SHORT, "content": [
                {"type": "text", "text": "Start", "cache_control": LONG},
                {"type": "text", "text": "End"},
            ]},
            {"role": "assistant", "content": "Not yet in prefix"},
        ],
    }
    original = json.dumps(body)
    tool, system, block, message = planner.extract_breakpoints(body)

    assert [(b.index, b.scope, b.ttl_label, b.ttl_seconds) for b in (tool, system, block, message)] == [
        (0, "tools", "5m", 300.0), (1, "system", "1h", 3600.0),
        (2, "messages", "1h", 3600.0), (3, "messages", "5m", 300.0),
    ]
    assert all(b.include_tools for b in (tool, system, block, message))
    assert [b.tool_prefix_count for b in (tool, system, block, message)] == [1, 2, 2, 2]
    assert tool.prefix_messages == ()
    assert system.prefix_messages == ({"role": "system", "content": "Initial"},)
    assert block.prefix_messages == (
        {"role": "system", "content": "Initial\nNext"}, {"role": "user", "content": "Start"},
    )
    assert message.prefix_messages == (
        {"role": "system", "content": "Initial\nNext"}, {"role": "user", "content": "Start\nEnd"},
    )
    assert json.dumps(body) == original
    block.prefix_messages[0]["content"] = "changed"
    assert message.prefix_messages[0]["content"] == "Initial\nNext"


def test_tool_cutoffs_allow_distinct_offsets_without_pseudo_messages():
    planner = Planner()
    breakpoints = planner.extract_breakpoints({"tools": [
        {"name": "first", "cache_control": LONG},
        {"name": "second", "cache_control": SHORT},
        {"name": "later"},
    ]})
    pending = iter(breakpoints)

    def encode(messages, include_tools):
        spec = next(pending)
        assert messages == spec.prefix_messages == ()
        assert include_tools
        return 20 * spec.tool_prefix_count

    assert planner.resolve_token_offsets(
        breakpoints, encode_prefix_len_fn=encode, total_prompt_tokens=90,
    ) == TokenPlan(((20, 3600.0, "1h"), (40, 300.0, "5m")), 3600.0)


def test_breakpoint_normalization_keeps_thinking_calls_and_tool_results():
    planner = Planner()
    body = {"system": "Use a tool", "messages": [
        {"role": "user", "content": "Find it."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Check"},
            {"type": "tool_use", "id": "call_x", "name": "lookup",
             "input": {"cache_control": "user data", "key": "é"}, "cache_control": SHORT},
            {"type": "text", "text": "Later"},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_x", "content": [
                {"type": "text", "text": "yes"}, {"type": "text", "text": "no"},
            ], "cache_control": LONG},
            {"type": "text", "text": "Not part of the marked prefix"},
        ]},
    ]}
    call, result = planner.extract_breakpoints(body)
    assert not call.include_tools and not result.include_tools
    assert call.prefix_messages == (
        {"role": "system", "content": "Use a tool"},
        {"role": "user", "content": "Find it."},
        {"role": "assistant", "content": "", "reasoning_content": "Check", "tool_calls": [
            {"id": "call_x", "type": "function", "function": {
                "name": "lookup", "arguments": '{"cache_control": "user data", "key": "é"}',
            }},
        ]},
    )
    assert result.prefix_messages[-2]["content"] == "Later"
    assert result.prefix_messages[-1] == {
        "role": "tool", "tool_call_id": "call_x", "content": "yes\nno",
    }


@pytest.mark.parametrize("body,match", [
    ({"tools": [{"name": "tool", "cache_control": {"type": "permanent"}}]}, "ephemeral"),
    ({"system": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral", "ttl": None}}]}, "ttl"),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "a", "cache_control": False}]}]}, "object"),
    ({"messages": [{"role": "user", "content": "a", "cache_control": {"ttl": "1h"}}]}, "ephemeral"),
])
def test_rejects_invalid_markers_in_each_allowed_location(body, match):
    with pytest.raises(ValueError, match=match):
        Planner().extract_breakpoints(body)


def test_limit_counts_all_markers_including_dual_markers_on_last_block():
    planner = Planner()
    body = {
        "tools": [{"name": "tool", "cache_control": LONG}],
        "system": [{"type": "text", "text": "system", "cache_control": SHORT}],
        "messages": [{"role": "user", "cache_control": SHORT, "content": [
            {"type": "text", "text": "first", "cache_control": SHORT},
            {"type": "text", "text": "last", "cache_control": LONG},
        ]}],
    }
    with pytest.raises(ValueError, match="4"):
        planner.extract_breakpoints(body)
    del body["tools"]
    marks = planner.extract_breakpoints(body)
    assert len(marks) == 4
    assert marks[-1].prefix_messages == marks[-2].prefix_messages
    with pytest.raises(ValueError, match="3"):
        planner.extract_breakpoints(body, max_breakpoints=3)
    assert planner.extract_breakpoints({"messages": [{"role": "user", "content": "unmarked"}]}) == ()


def test_resolve_clamps_and_deduplicates_offsets_preferring_longer_ttl():
    planner = Planner()
    marks = planner.extract_breakpoints({
        "system": [{"type": "text", "text": "first", "cache_control": SHORT}],
        "messages": [{"role": "user", "cache_control": SHORT, "content": [
            {"type": "text", "text": "a", "cache_control": LONG},
            {"type": "text", "text": "b", "cache_control": SHORT},
        ]}],
    })
    offsets = iter([0, 25, 100, 25])
    plan = planner.resolve_token_offsets(marks, encode_prefix_len_fn=lambda *_: next(offsets), total_prompt_tokens=80)
    assert plan == TokenPlan(((25, 3600.0, "1h"), (80, 300.0, "5m")), 3600.0)
    empty = planner.resolve_token_offsets(marks, encode_prefix_len_fn=lambda *_: 0, total_prompt_tokens=1)
    assert empty == TokenPlan((), 300.0)
    with pytest.raises(ValueError):
        planner.resolve_token_offsets(marks, encode_prefix_len_fn=lambda *_: -1, total_prompt_tokens=80)


@pytest.mark.parametrize("matched,expected", [
    (0, Usage(20, 0, 80, 50, 30)),
    (20, Usage(20, 20, 60, 30, 30)),
    (35, Usage(20, 35, 45, 20, 25)),
    (70, Usage(20, 70, 10, 10, 0)),
    (90, Usage(10, 90, 0, 0, 0)),
    (-2, Usage(20, 0, 80, 50, 30)),
    (105, Usage(0, 100, 0, 0, 0)),
])
def test_usage_assigns_each_unmatched_segment_to_its_ending_breakpoint(matched, expected):
    plan = TokenPlan(((30, 300, "5m"), (60, 3600, "1h"), (80, 300, "5m")), 3600)
    usage = Planner().attribute_usage(total_prompt_tokens=100, matched_cached_tokens=matched, token_plan=plan)
    assert usage == expected
    assert usage.to_anthropic_usage_dict(17) == {
        "input_tokens": expected.input_tokens,
        "cache_read_input_tokens": expected.cache_read_input_tokens,
        "cache_creation_input_tokens": expected.cache_creation_input_tokens,
        "cache_creation": {
            "ephemeral_5m_input_tokens": expected.ephemeral_5m_input_tokens,
            "ephemeral_1h_input_tokens": expected.ephemeral_1h_input_tokens,
        },
        "output_tokens": 17,
    }


def test_usage_partitions_tokens_with_or_without_breakpoints_over_varied_inputs():
    planner = Planner()
    rng = random.Random(908)
    for _ in range(100):
        total = rng.randrange(1, 101)
        matched = rng.randrange(total + 1)
        positions = sorted(rng.sample(range(1, total + 1), rng.randrange(min(total, 4) + 1)))
        points = tuple((pos, 300.0, "5m") if rng.randrange(2) else (pos, 3600.0, "1h") for pos in positions)
        expected = {"5m": 0, "1h": 0, "regular": 0}
        for token_index in range(matched + 1, total + 1):
            label = next((ttl for pos, _, ttl in points if token_index <= pos), "regular")
            expected[label] += 1
        result = planner.attribute_usage(
            total_prompt_tokens=total, matched_cached_tokens=matched,
            token_plan=TokenPlan(points, max((ttl for _, ttl, _ in points), default=300.0)),
        )
        assert result == Usage(expected["regular"], matched, expected["5m"] + expected["1h"],
                               expected["5m"], expected["1h"])


def test_planner_does_not_share_request_state_across_threads():
    planner = Planner()

    def extract(i):
        (mark,) = planner.extract_breakpoints({"messages": [
            {"role": "user", "content": str(i), "cache_control": SHORT},
        ]})
        return mark.prefix_messages[0]["content"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(extract, range(25))) == [str(i) for i in range(25)]


def test_cython_translates_cache_planner_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(cache.__file__).name
    shutil.copyfile(cache.__file__, source)
    cythonize(
        [Extension("_anthropic_prompt_cache_breakpoints_test", [str(source)])],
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
