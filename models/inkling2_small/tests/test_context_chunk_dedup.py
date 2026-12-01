from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from types import MappingProxyType

import pytest

from models.inkling2_small.serving.context_chunk_dedup import (
    CacheBreakpointHint,
    DedupedBlockRecord,
    IntraSessionBlockDeduplicatorV3,
    extract_cache_control_breakpoints,
)


_PAYLOAD = "résultat de lecture\n" * 220


def _tool(content=_PAYLOAD, call_id="read_1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_keeps_first_occurrence_and_reports_exact_savings():
    messages = [
        {"role": "system", "content": "Use the tools."},
        _tool(),
        _tool(_PAYLOAD + "changed", "read_other"),
        _tool(call_id="read_2"),
        _tool(call_id="read_3"),
    ]
    dedup = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0)
    result = dedup.deduplicate_messages(messages)

    assert result.deduped
    assert result.messages is not messages
    assert all(new is old for new, old in zip(result.messages[:3], messages[:3]))
    assert result.messages[3] is not messages[3]
    assert result.messages[3]["tool_call_id"] == "read_2"
    assert result.messages[4]["tool_call_id"] == "read_3"
    stub = result.messages[3]["content"]
    assert stub == result.messages[4]["content"]
    digest = sha256(_PAYLOAD.encode()).hexdigest()
    for fragment in ("1", "read_1", digest[:12], "220", str(len(_PAYLOAD))):
        assert fragment in stub
    assert 0 < len(stub) < len(_PAYLOAD)
    assert messages[3]["content"] == messages[4]["content"] == _PAYLOAD
    saved = len(_PAYLOAD) - len(stub)
    assert result.elided_blocks == tuple(
        DedupedBlockRecord(i, 1, "read_1", digest, len(_PAYLOAD), 220, saved)
        for i in (3, 4)
    )
    assert result.chars_saved == 2 * saved
    assert result.estimated_tokens_saved == int(2 * saved / 3.8)
    assert dedup.deduplicate_messages(messages) == result


def test_recent_messages_are_kept_verbatim():
    messages = [_tool(call_id=f"read_{i}") for i in range(4)]
    result = IntraSessionBlockDeduplicatorV3().deduplicate_messages(messages)

    assert [record.message_index for record in result.elided_blocks] == [1]
    assert result.messages[0] is messages[0]
    assert all(new is old for new, old in zip(result.messages[-2:], messages[-2:]))


def test_deduplicates_structured_results_without_touching_other_content():
    def result(call_id):
        return {
            "type": "tool_result",
            "tool_use_id": call_id,
            "is_error": True,
            "content": [{"type": "text", "text": _PAYLOAD}],
            "cache_control": {"type": "ephemeral"},
        }

    untouched = {"type": "text", "text": _PAYLOAD}
    first, second = result("original"), result("later")
    messages = [
        {"role": "user", "content": [untouched, first]},
        {"role": "user", "content": [untouched, second]},
    ]
    out = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0).deduplicate_messages(messages)

    assert out.messages[0] is messages[0]
    assert out.messages[1]["content"] is not messages[1]["content"]
    assert out.messages[1]["content"][0] is untouched
    replacement = out.messages[1]["content"][1]
    assert replacement["type"] == "tool_result"
    assert replacement["tool_use_id"] == "later"
    assert replacement["is_error"] is True
    assert replacement["cache_control"] is second["cache_control"]
    assert "original" in replacement["content"][0]["text"]
    assert second["content"] == [{"type": "text", "text": _PAYLOAD}]
    assert out.elided_blocks[0].first_tool_call_id == "original"


def test_deduplicates_tagged_user_strings_and_text_parts():
    tagged = "[Tool Result read_file]\n" + _PAYLOAD
    messages = [
        {"role": "assistant", "content": tagged},
        {"role": "user", "content": tagged},
        {"role": "user", "content": [tagged, {"type": "text", "text": tagged}]},
        {"role": "user", "content": "From the docs:\n" + tagged},
    ]
    result = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0).deduplicate_messages(messages)

    assert result.messages[0] is messages[0]
    assert result.messages[1] is messages[1]
    assert result.messages[3] is messages[3]
    assert len(result.elided_blocks) == 2
    assert all(r.first_seen_index == 1 and r.first_tool_call_id is None for r in result.elided_blocks)
    top = result.messages[2]["content"]
    assert top[0] == top[1]["text"]
    assert top[0].startswith("[Tool Result ")
    assert len(top[0]) < len(tagged)


def test_matches_normalized_tool_result_to_structured_text_only_result():
    parts = [{"type": "text", "text": "header"}, {"type": "text", "text": _PAYLOAD}]
    media = {"type": "image", "source": {"type": "base64", "data": "AA=="}}
    messages = [
        _tool("header\n" + _PAYLOAD, "normalized"),
        {"role": "user", "content": [{"type": "tool_result", "content": parts}]},
        {"role": "user", "content": [{"type": "tool_result", "content": [*parts, media]}]},
    ]
    out = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0).deduplicate_messages(messages)

    assert len(out.elided_blocks) == 1
    assert out.elided_blocks[0].first_tool_call_id == "normalized"
    assert out.messages[2] is messages[2]
    assert "normalized" in out.messages[1]["content"][0]["content"][0]["text"]


@pytest.mark.parametrize(
    ("messages", "config"),
    [
        ([_tool("tiny"), _tool("tiny")], {"min_chars": 1}),
        ([_tool("x" * 2047), _tool("x" * 2047)], {}),
        ([_tool(), _tool()], {"enabled": False}),
        ([_tool()], {}),
        ([], {}),
    ],
)
def test_no_elision_returns_new_list_with_original_messages(messages, config):
    result = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0, **config).deduplicate_messages(messages)

    assert not result.deduped
    assert isinstance(result.messages, list)
    assert result.messages is not messages
    assert all(new is old for new, old in zip(result.messages, messages, strict=True))
    assert result.elided_blocks == ()
    assert result.chars_saved == result.estimated_tokens_saved == 0


@pytest.mark.parametrize("role", ["user", "system", "developer"])
def test_compaction_preserves_original_messages_and_counts_skip(role):
    instruction = MappingProxyType({
        "role": role,
        "content": [MappingProxyType({
            "type": "text",
            "text": "Your task is to create a detailed summary of this conversation.",
        })],
    })
    messages = [_tool(), _tool(), instruction]
    dedup = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0)
    result = dedup.deduplicate_messages(messages)

    assert not result.deduped
    assert all(new is old for new, old in zip(result.messages, messages, strict=True))
    assert dedup.stats()["compaction_requests_skipped"] == 1


def test_scans_each_request_independently_and_updates_stats_atomically():
    dedup = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=0, chars_per_token=4)
    single = [_tool()]
    duplicate = [_tool(), _tool(call_id="read_2")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(dedup.deduplicate_messages, [single, duplicate] * 40))

    assert all(not r.deduped for r in results[::2])
    assert all(r.deduped for r in results[1::2])
    expected = {
        "requests_scanned": 80,
        "requests_deduped": 40,
        "blocks_elided": 40,
        "chars_saved": sum(r.chars_saved for r in results),
        "estimated_tokens_saved": sum(r.estimated_tokens_saved for r in results),
        "compaction_requests_skipped": 0,
    }
    assert results[1].estimated_tokens_saved == results[1].chars_saved // 4
    assert dedup.stats() == expected
    dedup.stats()["requests_scanned"] = 0
    assert dedup.stats() == expected


def test_cache_hints_include_marked_part_not_later_siblings():
    marker = {"type": "ephemeral"}
    messages = [
        {"role": "system", "content": "a" * 12, "cache_control": marker},
        {"role": "assistant", "content": "b" * 16},
        {"role": "user", "content": [
            {"type": "text", "text": "c" * 8, "cache_control": marker},
            {"type": "tool_result", "content": [
                {"type": "text", "text": "d" * 12, "cache_control": marker},
                {"type": "text", "text": "e" * 8},
            ], "cache_control": marker},
            {"type": "text", "text": "f" * 4, "cache_control": {"type": "unknown"}},
        ]},
        {"role": "tool", "content": "g" * 4, "cache_control": marker},
    ]

    assert extract_cache_control_breakpoints(messages, page_size=4, chars_per_token=4) == [
        CacheBreakpointHint(0, "system", "ephemeral", 3, 0),
        CacheBreakpointHint(2, "user", "ephemeral", 9, 8),
        CacheBreakpointHint(2, "user", "ephemeral", 12, 12),
        CacheBreakpointHint(2, "user", "ephemeral", 14, 12),
        CacheBreakpointHint(3, "tool", "ephemeral", 16, 16),
    ]
