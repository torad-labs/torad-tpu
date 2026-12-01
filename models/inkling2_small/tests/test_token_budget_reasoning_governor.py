"""Exercise the governor at the streaming decode boundary."""

from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import token_budget_reasoning_governor as governor
from models.inkling2_small.serving.chat_format import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_JSON,
    END_MESSAGE,
    MSG_MODEL,
    Inkling2StreamParser,
)
from models.inkling2_small.serving.token_budget_reasoning_governor import (
    LoopDetectionVerdict,
    ReasoningBudgetPolicyV3,
    TokenBudgetReasoningGovernorV3,
    detect_trailing_token_loop,
)

THINK, END, MODEL, TEXT, TOOL = range(1, 6)
MARKERS = {
    THINK: CONTENT_THINKING,
    END: END_MESSAGE,
    MODEL: MSG_MODEL,
    TEXT: CONTENT_TEXT,
    TOOL: CONTENT_TOOL_JSON,
}


@pytest.mark.parametrize(
    ("max_tokens", "changes", "cap"),
    [
        (16384, {}, 12288),
        (32768, {}, 24576),
        (2048, {"max_thinking_fraction": 0.9}, 1536),
        (2048, {"hard_thinking_cap_tokens": 100}, 100),
        (2048, {"hard_thinking_cap_tokens": 0}, 1536),
        (512, {}, 0),
        (512, {"max_thinking_fraction": 1.0, "hard_thinking_cap_tokens": 100}, 512),
    ],
)
def test_thinking_cap_preserves_answer_headroom(max_tokens, changes, cap):
    assert ReasoningBudgetPolicyV3(max_tokens, **changes).effective_thinking_cap() == cap


def test_exact_suffix_detection_across_supported_periods():
    for period in range(2, 65):
        motif = tuple(range(period))
        repeats = max(4, (24 + period - 1) // period)
        suffix = motif * repeats
        assert detect_trailing_token_loop((-1,) + suffix) == LoopDetectionVerdict(
            True, period, repeats, suffix
        )
        assert not detect_trailing_token_loop(suffix[:-1] + (-1,)).is_looping


def test_stutter_is_not_reported_as_a_multi_token_phrase():
    assert not detect_trailing_token_loop([7] * 23).is_looping
    assert detect_trailing_token_loop([7] * 24) == LoopDetectionVerdict(
        True, 1, 24, (7,) * 24
    )
    assert not detect_trailing_token_loop(
        [7] * 24, min_repeats=25
    ).is_looping
    assert not detect_trailing_token_loop([1, 2] * 12, min_repeats=13).is_looping


def test_detector_uses_only_the_bounded_suffix():
    class TailOnly:
        def __len__(self):
            return 100_000

        def __getitem__(self, index):
            assert index.indices(len(self)) == (len(self) - 12, len(self), 1)
            return (1, 2) * 6

    assert detect_trailing_token_loop(
        TailOnly(), max_period=2, min_repeats=4, min_total_tokens=8
    ) == LoopDetectionVerdict(True, 2, 6, (1, 2) * 6)


@pytest.mark.parametrize(
    ("next_content", "piece", "expected_text"),
    [(TEXT, "Here is the answer.", "Here is the answer."),
     (TOOL, '{"name":"example","args":{"key":1}}', "")],
)
def test_forced_transition_opens_a_parseable_reply(next_content, piece, expected_text):
    stream = TokenBudgetReasoningGovernorV3(
        ReasoningBudgetPolicyV3(16384, hard_thinking_cap_tokens=3),
        thinking_start_token_id=THINK,
        end_message_token_id=END,
        next_block_prefix_token_ids=[MODEL, next_content],
    )
    parser = Inkling2StreamParser()
    parser.feed(MSG_MODEL + CONTENT_THINKING + "Planning.")
    assert stream.observe_tokens([THINK, 10, 11]).thinking_budget_remaining == 1

    step = stream.observe_tokens([12])
    assert step.action == "close_thinking_now"
    assert (step.thinking_tokens_used, step.answer_tokens_used) == (3, 0)
    assert step.thinking_budget_remaining == 0
    assert step.forced_transition_tokens == (END, MODEL, next_content)
    assert stream.observe_tokens([]).action == "continue"

    parser.feed("".join(MARKERS[token] for token in step.forced_transition_tokens))
    reply = parser.feed(piece + END_MESSAGE)
    assert reply.content_delta == expected_text
    if next_content == TOOL:
        assert parser.all_tool_calls[0]["function"]["name"] == "example"
    answer = stream.observe_tokens([END, 13, 14])
    assert answer.action == "continue"
    assert (answer.thinking_tokens_used, answer.answer_tokens_used) == (3, 2)

    assert stream.observe_tokens([END, THINK]).action == "close_thinking_now"
    assert stream.stats()["thinking_tokens_used"] == 3
    assert stream.stats()["answer_tokens_used"] == 2


def test_phase_override_works_without_marker_ids():
    stream = TokenBudgetReasoningGovernorV3(
        ReasoningBudgetPolicyV3(512), next_block_prefix_token_ids=[MODEL, TEXT]
    )
    step = stream.observe_tokens([], in_thinking_override=True)
    assert step.action == "close_thinking_now"
    assert step.forced_transition_tokens == (MODEL, TEXT)
    assert stream.observe_tokens([10], in_thinking_override=True).action == "continue"
    answer = stream.observe_tokens([11], in_thinking_override=False)
    assert (answer.thinking_tokens_used, answer.answer_tokens_used) == (1, 1)
    assert stream.observe_tokens([], in_thinking_override=True).action == "close_thinking_now"


def test_loop_takes_precedence_at_the_thinking_cap():
    stream = TokenBudgetReasoningGovernorV3(
        ReasoningBudgetPolicyV3(2048, hard_thinking_cap_tokens=24),
        thinking_start_token_id=THINK,
        end_message_token_id=END,
    )
    assert stream.observe_tokens([THINK] + [10, 11] * 11 + [10]).action == "continue"
    step = stream.observe_tokens([11])
    assert step.action == "abort_repetition_loop"
    assert step.forced_transition_tokens == ()
    assert step.loop_verdict == LoopDetectionVerdict(True, 2, 12, (10, 11) * 12)
    assert step.thinking_budget_remaining == 0


def test_tool_args_loop_without_carrying_repetitions_across_blocks():
    stream = TokenBudgetReasoningGovernorV3(
        ReasoningBudgetPolicyV3(16384),
        thinking_start_token_id=THINK,
        end_message_token_id=END,
    )
    phrase = [10, 11, 12, 13, 14, 15]
    assert stream.observe_tokens([THINK] + phrase * 3).action == "continue"
    assert stream.observe_tokens([END] + phrase).action == "continue"
    assert stream.observe_tokens(phrase * 2).action == "continue"
    step = stream.observe_tokens(phrase)
    assert step.action == "abort_repetition_loop"
    assert (step.thinking_tokens_used, step.answer_tokens_used) == (18, 24)
    assert step.loop_verdict == LoopDetectionVerdict(True, 6, 4, tuple(phrase * 4))


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    pytest.importorskip("setuptools")
    from Cython.Build import cythonize

    source = tmp_path / Path(governor.__file__).name
    shutil.copyfile(governor.__file__, source)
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
