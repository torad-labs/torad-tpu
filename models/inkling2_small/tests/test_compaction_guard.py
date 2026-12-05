"""Unit tests for self-healing compaction headroom and last-resort overrun trimming."""

from __future__ import annotations

import copy
from typing import Any, Sequence

import pytest

from models.inkling2_small.serving.chat_format import render_inkling2_prompt
from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_ADVERTISED_CONTEXT,
    CompactionBudgetExceeded,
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


COMPACT_PROMPT = "Your task is to create a detailed summary of the conversation so far."


def _common_prefix_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _kept_len(res: Any, msgs: Sequence[dict[str, Any]]) -> int:
    """Number of leading messages passed through identical to the request."""
    n = 0
    for got, want in zip(res.messages, msgs):
        if got != want:
            break
        n += 1
    return n


def _assert_prefix_and_tail_untouched(res: Any, msgs: Sequence[dict[str, Any]]) -> int:
    """Prefix + tail are byte-identical; only synthetic notice message(s) sit between them."""
    kept = _kept_len(res, msgs)
    assert res.messages[-1] == msgs[-1]
    notice = res.messages[kept:-1]
    assert notice and "[Note:" in " ".join(str(m["content"]) for m in notice)
    return kept


def _assert_alternates(msgs: Sequence[dict[str, Any]]) -> None:
    roles = [m["role"] for m in msgs if m["role"] not in ("system", "developer")]
    assert roles[0] == "user"
    assert all(a != b or a == "tool" for a, b in zip(roles, roles[1:])), roles


def _assert_tool_integrity(msgs: Sequence[dict[str, Any]]) -> None:
    """Every tool call has exactly its result right after it, and every result has its call."""
    open_ids: set[str] = set()
    for m in msgs:
        role = m.get("role")
        content = m.get("content")
        blocks = content if isinstance(content, list) else []
        if role == "assistant":
            assert not open_ids, f"assistant turn started with unanswered tool calls {open_ids}"
            for tc in m.get("tool_calls") or []:
                open_ids.add(tc["id"])
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    open_ids.add(b["id"])
        elif role == "tool":
            assert m["tool_call_id"] in open_ids, f"orphan tool result {m['tool_call_id']}"
            open_ids.discard(m["tool_call_id"])
        elif role == "user":
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    assert b["tool_use_id"] in open_ids, f"orphan tool_result {b['tool_use_id']}"
                    open_ids.discard(b["tool_use_id"])
    assert not open_ids, f"unanswered tool calls {open_ids}"


def _openai_tool_group(i: int, words: int) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": f"calling t{i}",
            "tool_calls": [{"id": f"call_{i}", "function": {"name": f"tool{i}", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": f"call_{i}", "content": " ".join([f"out{i}"] * words)},
    ]


def _anthropic_tool_group(i: int, words: int) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": f"tu_{i}", "name": f"atool{i}", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": " ".join([f"res{i}"] * words)}],
        },
    ]


def test_compaction_overrun_trims_trailing_groups_and_keeps_cached_prefix():
    msgs = [
        {"role": "system", "content": "You are Claude Code."},
        # Groups 0 and 1: already-cached history. MUST stay 100% untouched.
        {"role": "user", "content": " ".join(["cached_u1"] * 25)},
        *_openai_tool_group(1, 25),
        # Group 2: trailing huge tool dump that blew the context.
        *_openai_tool_group(2, 80),
        {"role": "user", "content": COMPACT_PROMPT},
    ]
    leading, groups, tail = partition_compaction_messages(msgs)
    assert len(leading) == 1 and len(tail) == 1
    assert [len(g) for g in groups] == [1, 2, 2]

    orig_toks = _word_encode(msgs)
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=170, output_reserve=25
    )
    assert res.is_compaction is True
    assert res.trimmed_messages == 2  # only the trailing group (assistant + tool), atomically
    assert len(res.prompt_tokens) <= 145
    # System prompt and cached history are the same objects/values and the same tokens.
    assert res.messages[:4] == msgs[:4]
    assert _common_prefix_len(res.prompt_tokens, orig_toks) >= len(_word_encode(msgs[:4]))
    # The compaction instruction survives unmodified; a separate notice carries the digest.
    assert _assert_prefix_and_tail_untouched(res, msgs) == 4
    notice = " ".join(str(m["content"]) for m in res.messages[4:-1])
    assert "tool2" in notice
    _assert_tool_integrity(res.messages)


def test_trim_drops_the_fewest_trailing_groups_to_maximize_reuse():
    # 150 equal turns; overflow by about four messages. The real failure reused 24,576 of 386,288
    # tokens because the oldest groups were dropped; trailing trim must reuse nearly everything.
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(150):
        msgs.append({"role": "user", "content": " ".join([f"u{i}"] * 50)})
        msgs.append({"role": "assistant", "content": " ".join([f"a{i}"] * 50)})
    msgs.append({"role": "user", "content": COMPACT_PROMPT})
    orig_toks = _word_encode(msgs)
    n = len(orig_toks)
    budget = n - 220
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=budget + 400, output_reserve=400
    )
    # Dropping ~220 tokens plus the note/digest (~300 words here) takes about 11 messages of 50.
    assert 0 < res.trimmed_messages <= 14
    assert len(res.prompt_tokens) <= budget
    reused = _common_prefix_len(res.prompt_tokens, orig_toks)
    assert reused >= n - 14 * 50 - 20, (reused, n)
    assert reused / n > 0.95


def test_rendered_prompt_and_tokens_keep_leading_prefix_with_real_renderer():
    tools = [{"type": "function", "function": {"name": "read", "description": "read", "parameters": {}}}]
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "You are Claude Code."}]
    for i in range(8):
        msgs.append({"role": "user", "content": f"step {i} " + "x" * 120})
        msgs.extend(_openai_tool_group(i, 20))
    msgs.append({"role": "user", "content": COMPACT_PROMPT})

    def encode(ms: Sequence[dict[str, Any]]) -> list[int]:
        return list(render_inkling2_prompt(ms, tools=tools, reasoning_effort="low").encode("utf-8"))

    orig = encode(msgs)
    budget = len(orig) - 700
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=encode, max_context=budget + 100, output_reserve=100
    )
    assert res.trimmed_messages > 0
    assert len(res.prompt_tokens) <= budget

    kept = _assert_prefix_and_tail_untouched(res, msgs)
    assert kept > 1
    kept_render = render_inkling2_prompt(msgs[:kept], tools=tools, reasoning_effort="low")
    full_render = render_inkling2_prompt(res.messages, tools=tools, reasoning_effort="low")
    assert full_render.startswith(kept_render)
    assert res.prompt_tokens[: len(kept_render.encode("utf-8"))] == orig[: len(kept_render.encode("utf-8"))]
    # Whole groups only: the cut never lands between a tool call and its result.
    _assert_tool_integrity(msgs[:kept])
    _assert_tool_integrity(res.messages)


@pytest.mark.parametrize("make_group", [_openai_tool_group, _anthropic_tool_group])
def test_tool_groups_stay_atomic_at_every_budget(make_group):
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs.append({"role": "user", "content": " ".join([f"q{i}"] * 10)})
        msgs.extend(make_group(i, 30))
    msgs.append({"role": "user", "content": COMPACT_PROMPT})
    snapshot = copy.deepcopy(msgs)
    orig_toks = _word_encode(msgs)

    fitted = failed = 0
    for max_context in range(8, len(orig_toks) + 40, 3):
        try:
            res = fit_compaction_messages_to_budget(
                msgs, encode_fn=_word_encode, max_context=max_context, output_reserve=max_context // 4
            )
        except CompactionBudgetExceeded:
            failed += 1
            continue
        fitted += 1
        budget = max_context - min(max_context // 4, max(1, max_context // 4))
        assert len(res.prompt_tokens) <= budget
        assert res.prompt_tokens == _word_encode(res.messages)
        _assert_tool_integrity(res.messages)
        if res.trimmed_messages:
            _assert_prefix_and_tail_untouched(res, msgs)
    assert fitted and failed
    assert msgs == snapshot  # input is never mutated


def _alternating_conversation(turns: int, words: int) -> list[dict[str, Any]]:
    """Strictly alternating user/assistant turns, every second one a tool_use/tool_result pair."""
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": " ".join([f"q{i}"] * words)})
        if i % 2:
            use, result = _anthropic_tool_group(i, words)
            msgs.extend([use, result])
        msgs.append({"role": "assistant", "content": " ".join([f"a{i}"] * words)})
    msgs.append({"role": "user", "content": COMPACT_PROMPT})
    return msgs


def test_notice_never_creates_adjacent_user_turns_and_never_edits_prefix_or_tail():
    msgs = _alternating_conversation(30, 12)
    _assert_alternates(msgs)
    n = len(_word_encode(msgs))
    kept_roles: set[str] = set()
    tails: set[str] = set()
    for max_context in range(60, n + 60, 4):
        try:
            res = fit_compaction_messages_to_budget(
                msgs, encode_fn=_word_encode, max_context=max_context, output_reserve=max_context // 4
            )
        except CompactionBudgetExceeded:
            continue
        if not res.trimmed_messages:
            continue
        kept = _assert_prefix_and_tail_untouched(res, msgs)
        kept_roles.add(str(res.messages[kept - 1]["role"]))
        _assert_alternates(res.messages)
        _assert_tool_integrity(res.messages)
        tails.add(res.messages[-1]["role"])
    # The sweep must have cut after both a user turn and an assistant turn.
    assert {"user", "assistant"} <= kept_roles
    assert tails == {"user"}


def test_tool_turn_tail_after_a_user_turn_gets_an_assistant_bridge_not_a_merge():
    use, result = _anthropic_tool_group(5, 1)
    result["content"].append({"type": "text", "text": COMPACT_PROMPT})
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "kept question"},
        {"role": "assistant", "content": " ".join(["dropped"] * 80)},
        {"role": "user", "content": " ".join(["dropped"] * 80)},
        use,
        result,
    ]
    # Tail = [use, result]; prefix ends on a plain user turn after the trailing groups go.
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=140, output_reserve=35
    )
    assert res.trimmed_messages > 0
    assert res.messages[:2] == msgs[:2]
    assert res.messages[-2:] == [use, result]
    assert [m["role"] for m in res.messages[2:-2]] == ["assistant", "user"]
    _assert_alternates(res.messages)


def test_final_tool_turn_is_kept_byte_identical_and_in_order():
    old = [
        {"role": "user", "content": " ".join(["old"] * 70)},
        {"role": "assistant", "content": " ".join(["older"] * 70)},
    ]
    use, result = _anthropic_tool_group(9, 1)
    result["content"].append({"type": "text", "text": COMPACT_PROMPT})
    msgs = [{"role": "system", "content": "sys"}, *old, use, result]
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=100, output_reserve=20
    )
    assert res.trimmed_messages > 0
    assert res.messages[-2:] == [use, result]
    roles = [m["role"] for m in res.messages]
    assert all(a != "user" or b != "user" for a, b in zip(roles, roles[1:]))
    _assert_tool_integrity(res.messages)


def test_compaction_that_cannot_fit_fails_explicitly_instead_of_serving_over_budget():
    huge_tail = {"role": "user", "content": COMPACT_PROMPT + " " + " ".join(["pad"] * 200)}
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        huge_tail,
    ]
    snapshot = copy.deepcopy(msgs)
    with pytest.raises(CompactionBudgetExceeded) as ei:
        fit_compaction_messages_to_budget(
            msgs, encode_fn=_word_encode, max_context=100, output_reserve=20
        )
    assert ei.value.budget_tokens == 80
    assert ei.value.prompt_tokens == len(_word_encode(msgs))
    assert isinstance(ei.value, ValueError)  # the /v1/responses path already maps ValueError to 400
    assert msgs == snapshot

    # Nothing trimmable at all (system + compaction prompt only) fails the same way.
    with pytest.raises(CompactionBudgetExceeded):
        fit_compaction_messages_to_budget(
            [{"role": "system", "content": "sys"}, huge_tail],
            encode_fn=_word_encode,
            max_context=100,
            output_reserve=20,
        )


def test_compaction_exactly_at_budget_is_untouched():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": " ".join(["w"] * 40)},
        {"role": "user", "content": COMPACT_PROMPT},
    ]
    n = len(_word_encode(msgs))
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=n + 20, output_reserve=20
    )
    assert res.trimmed_messages == 0 and res.messages == msgs


def test_ordinary_requests_are_never_trimmed_or_rejected_by_the_guard():
    # A compaction marker in OLD history must not turn a normal turn into a trimmable one.
    msgs = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": COMPACT_PROMPT},
        {"role": "assistant", "content": " ".join(["summary"] * 200)},
        *_openai_tool_group(1, 200),
        {"role": "user", "content": "now run the tests"},
    ]
    snapshot = copy.deepcopy(msgs)
    res = fit_compaction_messages_to_budget(
        msgs, encode_fn=_word_encode, max_context=100, output_reserve=20
    )
    assert res.is_compaction is False
    assert res.trimmed_messages == 0
    assert res.messages == snapshot
    assert len(res.prompt_tokens) > 100  # over-length ordinary prompts are left for the caller's own 400
