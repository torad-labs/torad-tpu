"""Unit tests for self-healing compaction headroom and last-resort overrun trimming."""

from __future__ import annotations

from typing import Any, Sequence

from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_PHYSICAL_MAX_CONTEXT,
    fit_compaction_messages_to_budget,
    is_compaction_request,
    partition_compaction_messages,
    resolve_advertised_context,
)


def _word_encode(messages: Sequence[dict[str, Any]]) -> list[int]:
    toks: list[int] = []
    for idx, m in enumerate(messages):
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        words = str(content).split()
        toks.extend([idx + 1] * max(1, len(words)))
        if m.get("tool_calls"):
            toks.extend([99] * 5)
    return toks


def test_resolve_advertised_context_gives_32k_landing_strip():
    assert DEFAULT_PHYSICAL_MAX_CONTEXT == 442_368
    assert DEFAULT_ADVERTISED_CONTEXT == 409_600
    # Default 432K physical advertises 400K (409,600) -> 32K invisible landing strip for compactions
    assert resolve_advertised_context(442_368) == 409_600
    # Explicit 320K physical also preserves the 32K landing strip (288K = 294,912)
    assert resolve_advertised_context(327_680) == 294_912
    # Smaller physical context advertises itself verbatim
    assert resolve_advertised_context(131_072) == 131_072
    # Explicit override respected and clamped to physical max
    assert resolve_advertised_context(327_680, 262_144) == 262_144
    assert resolve_advertised_context(327_680, 400_000) == 327_680
    assert resolve_advertised_context(442_368, 409_600) == 409_600


def test_is_compaction_request_respects_dr141_no_history_false_positives():
    # Positive: compaction prompt in final user message
    assert is_compaction_request(
        [
            {"role": "system", "content": "You are Claude Code."},
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": "done"},
            {
                "role": "user",
                "content": "Your task is to create a detailed summary of the conversation so far.",
            },
        ]
    )

    # Positive: compaction marker in system prompt
    assert is_compaction_request(
        [
            {"role": "system", "content": "You are tasked with summarizing conversations concisely."},
            {"role": "user", "content": "go"},
        ]
    )

    # Negative (DR-141): marker in an EARLIER user message followed by a tool turn -> NOT compaction!
    assert not is_compaction_request(
        [
            {"role": "system", "content": "You are Claude Code."},
            {
                "role": "user",
                "content": "Your task is to create a detailed summary of the conversation so far.",
            },
            {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "file contents"},
        ]
    )

    # Negative: ordinary user prompt
    assert not is_compaction_request(
        [
            {"role": "system", "content": "You are Claude Code."},
            {"role": "user", "content": "run pytest now"},
        ]
    )


def test_normal_overflow_is_never_silently_trimmed():
    msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": " ".join(["tok"] * 80)},
        {"role": "assistant", "content": " ".join(["ans"] * 80)},
        {"role": "user", "content": "continue please"},
    ]
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=100, output_reserve=20
    )
    assert res.is_compaction is False
    assert res.trimmed_messages == 0
    assert res.messages == msgs
    assert len(res.prompt_tokens) > 100


def test_compaction_within_landing_strip_is_untouched_for_100pct_prefix_cache():
    msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": " ".join(["work"] * 30)},
        {"role": "assistant", "content": " ".join(["done"] * 30)},
        {
            "role": "user",
            "content": "Your task is to create a detailed summary of the conversation.",
        },
    ]
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=200, output_reserve=40
    )
    assert res.is_compaction is True
    assert res.trimmed_messages == 0
    assert res.messages == msgs


def test_compaction_overrun_trims_oldest_atomic_tool_groups_cleanly():
    msgs = [
        {"role": "system", "content": "You are Claude Code."},
        # Group 0 (oldest user)
        {"role": "user", "content": " ".join(["old_u1"] * 40)},
        # Group 1 (assistant tool_call + tool result — MUST stay atomic!)
        {
            "role": "assistant",
            "content": "calling read",
            "tool_calls": [{"id": "call_1", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": " ".join(["old_tool"] * 40)},
        # Group 2 (recent turn — should survive!)
        {"role": "user", "content": " ".join(["recent_u"] * 15)},
        # Group 3 (recent assistant — should survive!)
        {"role": "assistant", "content": " ".join(["recent_a"] * 15)},
        # Final compaction prompt — MUST survive!
        {
            "role": "user",
            "content": "Your task is to create a detailed summary of the conversation so far.",
        },
    ]
    leading, groups, tail = partition_compaction_messages(msgs)
    assert len(leading) == 1
    assert len(tail) == 1
    # Group 1 must pair assistant + tool atomically
    assert len(groups[1]) == 2
    assert groups[1][0]["role"] == "assistant"
    assert groups[1][1]["role"] == "tool"

    # Total ~130 words; max_context=120 with reserve=30 -> target=90 tokens.
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=120, output_reserve=30
    )
    assert res.is_compaction is True
    assert res.trimmed_messages >= 1
    assert len(res.prompt_tokens) <= 90
    # System prompt preserved
    assert res.messages[0]["role"] == "system"
    # Final compaction instruction preserved
    assert "detailed summary of the conversation" in res.messages[-1]["content"]
    # No orphaned tool messages (every role=='tool' must be preceded by assistant with tool_calls or another tool)
    for idx, m in enumerate(res.messages):
        if m["role"] == "tool":
            prev = res.messages[idx - 1]
            assert prev["role"] == "tool" or (prev["role"] == "assistant" and prev.get("tool_calls"))
    # Recent turns preserved
    joined = " ".join(str(m.get("content", "")) for m in res.messages)
    assert "recent_u" in joined
    assert "recent_a" in joined
