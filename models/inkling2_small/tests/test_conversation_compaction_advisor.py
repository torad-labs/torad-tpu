"""Verify safe compaction cutpoints, context urgency, and content-free statistics."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import conversation_compaction_advisor as compaction


def msg(role, content="fixture"):
    return {"role": role, "content": content}


def openai_calls(*ids):
    return {"role": "assistant", "tool_calls": [
        {"id": identifier, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for identifier in ids
    ]}


def openai_result(identifier):
    return {"role": "tool", "tool_call_id": identifier, "content": "tool output"}


def anthropic_result(*ids):
    return {
        "role": "user",
        "content": [
            *({"type": "tool_result", "tool_use_id": identifier, "content": "output"} for identifier in ids),
            {"type": "text", "text": "Follow-up in the same message."},
        ],
    }


def test_openai_tool_call_and_all_results_stay_in_one_unit():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [
        msg("system"), msg("developer"), msg("user"), openai_calls("a", "b"),
        openai_result("a"), openai_result("b"), msg("user", "continue"),
    ]
    snapshot = deepcopy(messages)
    # Desired cut would land at result a. The closer safe start is the call.
    assert advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.6) == (3, 2, 4)
    for ratio in (0.0, 0.2, 0.33, 0.45, 0.6, 0.8, 1.0):
        cut, leading, tail = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=ratio)
        assert cut in (3, 6) and leading == 2 and tail == len(messages) - cut
    assert messages == snapshot


def test_anthropic_result_messages_are_indivisible_even_when_mixed_with_user_text():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [
        msg("system"), msg("user"),
        msg("assistant", [
            {"type": "thinking", "thinking": "internal"},
            {"type": "tool_use", "id": "a", "name": "lookup", "input": {}},
            {"type": "tool_use", "id": "b", "name": "lookup", "input": {}},
        ]),
        anthropic_result("a", "b"),
        msg("user", "Next turn"), msg("assistant", "Answer"),
    ]
    assert advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.6) == (2, 1, 4)
    cut, _, _ = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.4)
    assert cut == 4


def test_nonadjacent_results_and_nested_exchanges_stay_on_same_side_of_cut():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [
        msg("system"), msg("user"), openai_calls("outer"), msg("assistant"),
        openai_calls("inner"), openai_result("outer"), anthropic_result("inner"),
        msg("user", "New turn"),
    ]
    for ratio in (0.0, 0.3, 0.5, 0.6, 1.0):
        cut, _, _ = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=ratio)
        assert cut in (2, 7)


def test_late_instruction_is_never_removed_by_a_middle_cut():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [
        msg("system"), msg("user"), msg("assistant"),
        msg("developer", "Must remain verbatim"), msg("user"), msg("assistant"),
    ]
    assert advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.0) == (3, 1, 3)


@pytest.mark.parametrize(("messages", "expected"), [
    ([], (None, 0, 0)),
    ([msg("system"), msg("developer")], (None, 2, 0)),
    ([msg("developer"), msg("user")], (None, 1, 1)),
    ([msg("system"), openai_calls("a"), openai_result("a")], (None, 1, 2)),
    ([msg("developer"), openai_calls("a"), anthropic_result("a")], (None, 1, 2)),
    ([msg("system"), {"role": "assistant", "tool_calls": [{}]}, msg("tool")], (None, 1, 2)),
])
def test_no_cut_when_there_is_not_a_second_atomic_unit(messages, expected):
    assert compaction.ConversationCompactionAdvisorV3().find_atomic_cutpoint(messages) == expected


def test_final_tool_reply_is_retained_with_its_invocation_when_it_is_the_last_unit():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [msg("system"), msg("user"), openai_calls("last"), openai_result("last")]
    assert advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0) == (2, 1, 2)


def test_closest_boundary_tie_preserves_more_history():
    advisor = compaction.ConversationCompactionAdvisorV3()
    messages = [msg("user", str(i)) for i in range(5)]
    assert advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.5) == (2, 0, 3)


def test_generated_reordered_results_never_cross_a_cut():
    advisor = compaction.ConversationCompactionAdvisorV3()
    for widths, ratio in product(product(range(1, 4), repeat=3), (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)):
        messages = [msg("system"), msg("developer"), msg("user")]
        spans = []
        for group, width in enumerate(widths):
            call_at = len(messages)
            identifiers = [f"g{group}-c{item}" for item in range(width)]
            messages.extend([openai_calls(*identifiers), msg("assistant", "Interleaved metadata")])
            messages.extend(openai_result(identifier) for identifier in reversed(identifiers))
            spans.append((call_at, len(messages) - 1))
            messages.append(msg("user", "New turn"))
        cut, leading, tail = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=ratio)
        assert leading == 2 and 2 < cut < len(messages) and tail == len(messages) - cut
        assert all(not start < cut <= end for start, end in spans)
        assert messages[cut]["role"] != "tool"


@pytest.mark.parametrize(("prompt", "urgency", "headroom"), [
    (0, "none", 950),
    (799, "none", 151),
    (800, "soft_compact_soon", 150),
    (919, "soft_compact_soon", 31),
    (920, "hard_compact_now", 30),
    (1000, "hard_compact_now", 0),
    (1150, "hard_compact_now", 0),
    (1151, "over_limit", 0),
    (1200, "over_limit", 0),
])
def test_context_thresholds_are_inclusive_and_output_reserve_reduces_headroom(prompt, urgency, headroom):
    advisor = compaction.ConversationCompactionAdvisorV3(advertised_context=1000, hard_max_context=1200)
    messages = [msg("system"), msg("user"), msg("assistant"), msg("user")]
    result = advisor.evaluate(messages, prompt_tokens=prompt, reserved_output_tokens=50)

    assert result.prompt_tokens == prompt
    assert result.advertised_context == 1000 and result.hard_max_context == 1200
    assert result.utilization_ratio == prompt / 1000
    assert result.remaining_headroom_tokens == headroom
    assert result.urgency == urgency
    assert result.compaction_recommended == (urgency != "none")
    assert result.preserved_leading_system_count == 1
    assert result.safe_cut_message_index == (3 if result.compaction_recommended else None)
    assert result.preserved_tail_message_count == (1 if result.compaction_recommended else 3)


def test_require_user_boundary_and_large_output_reserve_urgency():
    advisor = compaction.ConversationCompactionAdvisorV3(advertised_context=1000, hard_max_context=1200)
    messages = [msg("system"), msg("user", "q1"), msg("assistant", "a1"), msg("user", "q2"), msg("assistant", "a2")]
    cut, leading, tail = advisor.find_atomic_cutpoint(messages, keep_tail_ratio=0.2, require_user_boundary=True)
    assert cut == 3 and messages[cut]["role"] == "user" and leading == 1 and tail == 2
    adv = advisor.evaluate(messages, prompt_tokens=500, reserved_output_tokens=600, require_user_boundary=True)
    assert adv.urgency == "hard_compact_now" and adv.remaining_headroom_tokens == 0
    assert adv.safe_cut_message_index == 3
    over = advisor.evaluate(messages, prompt_tokens=500, reserved_output_tokens=701, require_user_boundary=True)
    assert over.urgency == "over_limit"


def test_headers_offer_a_cut_only_when_one_exists():
    advisor = compaction.ConversationCompactionAdvisorV3(advertised_context=1000, hard_max_context=1200)
    no_cut = advisor.evaluate([openai_calls("a"), openai_result("a")], prompt_tokens=950, reserved_output_tokens=0)
    headers = advisor.format_advisory_headers(no_cut)
    assert headers["X-Torad-Compaction-Recommended"] == "true"
    assert headers["X-Torad-Compaction-Urgency"] == "hard_compact_now"
    assert float(headers["X-Torad-Context-Utilization"]) == 0.95
    assert headers["X-Torad-Context-Headroom-Tokens"] == "50"
    assert "X-Torad-Safe-Cut-Message-Index" not in headers

    cut = advisor.evaluate([msg("user"), msg("user")], prompt_tokens=950, reserved_output_tokens=0)
    assert advisor.format_advisory_headers(cut)["X-Torad-Safe-Cut-Message-Index"] == "1"
    low = advisor.evaluate([msg("user"), msg("user")], prompt_tokens=100)
    assert "X-Torad-Compaction-Recommended" not in advisor.format_advisory_headers(low)
    with pytest.raises(FrozenInstanceError):
        low.urgency = "changed"


def test_thread_safe_stats_keep_only_aggregate_counts():
    advisor = compaction.ConversationCompactionAdvisorV3(advertised_context=1000, hard_max_context=1200)
    messages = [msg("system", "private instructions"), msg("user", "private prompt"), msg("user")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda tokens: advisor.evaluate(messages, prompt_tokens=tokens), [100, 800, 950, 1200] * 50))
    stats = advisor.stats()
    assert stats == {
        "evaluations": 200, "recommendations": 150, "safe_cutpoints": 150,
        "urgency_counts": { "none": 50, "soft_compact_soon": 50, "hard_compact_now": 50, "over_limit": 50},
    }
    stats["urgency_counts"]["none"] = 0
    assert advisor.stats()["urgency_counts"]["none"] == 50
    assert "private" not in json.dumps(advisor.stats())


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    source = Path(compaction.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "conversation_compaction_advisor.c"
    subprocess.run([
        sys.executable, "-m", "cython", "-3", "-X",
        "annotation_typing=False,binding=True,embedsignature=False", "-o", str(output), str(source),
    ], check=True)
    assert output.stat().st_size > 0
