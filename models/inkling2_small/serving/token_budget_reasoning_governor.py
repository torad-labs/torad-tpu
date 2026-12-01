"""Bound reasoning and flag exact repetition in one streamed completion.

The caller supplies token IDs for the chat format's CONTENT_THINKING and
END_MESSAGE markers. The next block prefix can open a CONTENT_TEXT or
CONTENT_TOOL_JSON block after MSG_MODEL; the scheduler owns token injection.
"""

from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class ReasoningBudgetPolicyV3:
    max_tokens: int
    max_thinking_fraction: float = 0.75
    min_answer_headroom_tokens: int = 512
    hard_thinking_cap_tokens: int | None = None
    loop_max_period: int = 64
    loop_min_repeats: int = 4
    loop_min_total_tokens: int = 24

    def effective_thinking_cap(self) -> int:
        if (
            self.max_tokens <= self.min_answer_headroom_tokens
            and self.max_thinking_fraction >= 1.0
        ):
            return self.max_tokens
        return min(
            self.hard_thinking_cap_tokens or self.max_tokens,
            max(
                0,
                min(
                    int(self.max_tokens * self.max_thinking_fraction),
                    self.max_tokens - self.min_answer_headroom_tokens,
                ),
            ),
        )


@dataclass(frozen=True)
class LoopDetectionVerdict:
    is_looping: bool
    period: int
    repeat_count: int
    repeated_span_tokens: tuple[int, ...]


_NO_LOOP = LoopDetectionVerdict(False, 0, 0, ())


def detect_trailing_token_loop(
    tokens: Sequence[int],
    *,
    max_period: int = 64,
    min_repeats: int = 4,
    min_total_tokens: int = 24,
) -> LoopDetectionVerdict:
    """Report the shortest qualifying period and all its full copies in the window."""
    window_size = max_period * (min_repeats + 2)
    size = min(len(tokens), window_size)
    if size < max(1, min_repeats, min_total_tokens):
        return _NO_LOOP

    tail = tokens[-window_size:]
    for period in range(1, min(max_period, size) + 1):
        required = max(min_repeats, (min_total_tokens + period - 1) // period)
        if size < period * required:
            continue

        # Every token before the last period must match the one period ahead.
        start = size - period
        while start > 0 and tail[start - 1] == tail[start + period - 1]:
            start -= 1
        repeats = (size - start) // period
        if repeats < required or (period > 1 and len(set(tail[-period:])) < 2):
            continue
        return LoopDetectionVerdict(True, period, repeats, tuple(tail[-period * repeats:]))
    return _NO_LOOP


@dataclass(frozen=True)
class ReasoningStepDirective:
    action: Literal["continue", "close_thinking_now", "abort_repetition_loop"]
    thinking_tokens_used: int
    answer_tokens_used: int
    thinking_budget_remaining: int
    forced_transition_tokens: tuple[int, ...]
    loop_verdict: LoopDetectionVerdict | None
    reason: str


class TokenBudgetReasoningGovernorV3:
    """Keep completion-wide token counts and block-local repetition history."""

    def __init__(
        self,
        policy: ReasoningBudgetPolicyV3,
        *,
        thinking_start_token_id: int | None = None,
        end_message_token_id: int | None = None,
        next_block_prefix_token_ids: Sequence[int] = (),
    ) -> None:
        self._policy = policy
        self._thinking_cap = policy.effective_thinking_cap()
        self._thinking_start = thinking_start_token_id
        self._end_message = end_message_token_id
        self._transition = (
            ((end_message_token_id,) if end_message_token_id is not None else ())
            + tuple(next_block_prefix_token_ids)
        )
        self._tail: deque[int] = deque(
            maxlen=policy.loop_max_period * (policy.loop_min_repeats + 2)
        )
        self.in_thinking_block = False
        self._transition_requested = False
        self._thinking_tokens = 0
        self._answer_tokens = 0
        self._forced_closures = 0
        self._loop_aborts = 0

    def _start_block(self, in_thinking: bool) -> None:
        self.in_thinking_block = in_thinking
        self._transition_requested = False
        self._tail.clear()

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        *,
        in_thinking_override: bool | None = None,
    ) -> ReasoningStepDirective:
        """Observe new IDs and make a decision at the newest decode position.

        The override supplies the phase at chunk entry; configured markers
        can then switch it within the chunk. Boundary markers are not charged
        as thinking or answer content. Feed each decode step to stop at the cap.
        """
        if in_thinking_override is not None and in_thinking_override != self.in_thinking_block:
            self._start_block(in_thinking_override)
        for token in token_ids:
            if token == self._thinking_start:
                if not self.in_thinking_block:
                    self._start_block(True)
                continue
            if token == self._end_message:
                self._start_block(False)
                continue
            if self.in_thinking_block:
                self._thinking_tokens += 1
            else:
                self._answer_tokens += 1
            self._tail.append(token)

        policy = self._policy
        loop = detect_trailing_token_loop(
            tuple(self._tail),
            max_period=policy.loop_max_period,
            min_repeats=policy.loop_min_repeats,
            min_total_tokens=policy.loop_min_total_tokens,
        )
        action: Literal["continue", "close_thinking_now", "abort_repetition_loop"]
        transition: tuple[int, ...] = ()
        remaining = max(0, self._thinking_cap - self._thinking_tokens)
        if loop.is_looping:
            self._loop_aborts += 1
            action = "abort_repetition_loop"
            reason = "exact_repetition_at_stream_tail"
        elif self.in_thinking_block and remaining == 0 and not self._transition_requested:
            self._transition_requested = True
            self._forced_closures += 1
            action = "close_thinking_now"
            transition = self._transition
            reason = "thinking_budget_exhausted"
        else:
            action = "continue"
            reason = ""

        return ReasoningStepDirective(
            action,
            self._thinking_tokens,
            self._answer_tokens,
            remaining,
            transition,
            loop if loop.is_looping else None,
            reason,
        )

    def stats(self) -> dict[str, int]:
        """Return token usage and emitted interventions for this completion."""
        return {
            "thinking_tokens_used": self._thinking_tokens,
            "answer_tokens_used": self._answer_tokens,
            "forced_thinking_closures": self._forced_closures,
            "repetition_loop_aborts": self._loop_aborts,
        }
