# cython: annotation_typing=False
"""Bound reasoning, enforce strict client `max_tokens` ceilings, and flag exact repetition.

The caller supplies token IDs for the chat format's CONTENT_THINKING and
END_MESSAGE markers. The next block prefix can open a CONTENT_TEXT or
CONTENT_TOOL_JSON block after MSG_MODEL; the scheduler owns token injection.

Invariants:
- `effective_max_tokens` NEVER inflates above an explicit `client_max_tokens`
  (combined reasoning + content + control tokens <= `client_max_tokens`).
- Non-streaming (`stream=False`) and lightweight/small-budget helper calls cap
  internal thinking aggressively so completions reach their answer/tool-call
  within `max_tokens` instead of burning decode slots after client disconnect.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence


DEFAULT_NON_STREAM_MAX_THINKING_FRACTION = 0.35
DEFAULT_NON_STREAM_HARD_THINKING_CAP_TOKENS = 512
DEFAULT_SMALL_MAX_TOKENS_THRESHOLD = 256
DEFAULT_LIGHTWEIGHT_CLASSIFIER_THINKING_CAP = 128


@dataclass(frozen=True)
class TokenBudgetAllocationV3:
    """Resolved, strictly bounded completion & reasoning token budgets for one request."""

    effective_max_tokens: int
    effective_thinking_cap: int
    reserved_answer_headroom: int
    client_max_tokens: int | None
    is_streaming: bool
    lightweight_classifier: bool
    clamped_from_requested_max: bool
    reason: str


@dataclass(frozen=True)
class ReasoningBudgetPolicyV3:
    max_tokens: int
    max_thinking_fraction: float = 0.75
    min_answer_headroom_tokens: int = 512
    hard_thinking_cap_tokens: int | None = None
    loop_max_period: int = 64
    loop_min_repeats: int = 4
    loop_min_total_tokens: int = 24
    client_max_tokens: int | None = None
    is_streaming: bool = True
    non_stream_max_thinking_fraction: float = DEFAULT_NON_STREAM_MAX_THINKING_FRACTION
    non_stream_hard_thinking_cap_tokens: int = DEFAULT_NON_STREAM_HARD_THINKING_CAP_TOKENS
    small_max_tokens_threshold: int = DEFAULT_SMALL_MAX_TOKENS_THRESHOLD
    lightweight_classifier: bool = False
    allow_zero_hard_cap: bool = False

    def effective_max_tokens(self) -> int:
        """Return total output ceiling, NEVER inflating above `client_max_tokens`."""
        base = max(0, int(self.max_tokens))
        if self.client_max_tokens is not None:
            return min(base, max(0, int(self.client_max_tokens)))
        return base

    def effective_thinking_cap(self) -> int:
        """Return internal thinking cap, strictly <= `effective_max_tokens()`."""
        total_cap = self.effective_max_tokens()
        if total_cap <= 0:
            return 0
        if self.allow_zero_hard_cap and self.hard_thinking_cap_tokens == 0:
            return 0

        explicit_hard = (
            max(0, int(self.hard_thinking_cap_tokens))
            if (
                self.hard_thinking_cap_tokens is not None
                and (self.hard_thinking_cap_tokens > 0 or self.allow_zero_hard_cap)
            )
            else total_cap
        )

        # Non-streaming helper/classifier calls or explicit lightweight classifiers
        # cap internal thinking tightly so they emit an answer/tool-call before
        # client timeouts or max_tokens exhaustion.
        if not self.is_streaming or self.lightweight_classifier:
            if total_cap <= max(0, int(self.small_max_tokens_threshold)):
                return 0
            if self.lightweight_classifier:
                frac_cap = int(total_cap * min(max(0.0, self.max_thinking_fraction), 0.25))
                headroom = min(max(0, int(self.min_answer_headroom_tokens)), total_cap // 2)
                return min(
                    total_cap,
                    explicit_hard,
                    DEFAULT_LIGHTWEIGHT_CLASSIFIER_THINKING_CAP,
                    max(0, min(frac_cap, total_cap - headroom)),
                )
            non_stream_frac = min(
                max(0.0, float(self.max_thinking_fraction)),
                max(0.0, float(self.non_stream_max_thinking_fraction)),
            )
            non_stream_hard = max(0, int(self.non_stream_hard_thinking_cap_tokens))
            return min(
                total_cap,
                explicit_hard,
                non_stream_hard,
                max(
                    0,
                    min(
                        int(total_cap * non_stream_frac),
                        total_cap - max(0, int(self.min_answer_headroom_tokens)),
                    ),
                ),
            )

        if (
            total_cap <= self.min_answer_headroom_tokens
            and self.max_thinking_fraction >= 1.0
        ):
            return total_cap
        return min(
            total_cap,
            explicit_hard,
            max(
                0,
                min(
                    int(total_cap * self.max_thinking_fraction),
                    total_cap - self.min_answer_headroom_tokens,
                ),
            ),
        )

    @classmethod
    def for_request(
        cls,
        *,
        client_max_tokens: int | None,
        default_max_tokens: int = 4096,
        stream: bool = True,
        requested_thinking_budget: int | None = None,
        reasoning_effort: str | float | None = None,
        tool_count: int = 0,
        system_prompt_chars: int = 0,
        compact: bool = False,
        min_answer_headroom_tokens: int = 512,
        max_thinking_fraction: float = 0.75,
        non_stream_max_thinking_fraction: float = DEFAULT_NON_STREAM_MAX_THINKING_FRACTION,
        non_stream_hard_thinking_cap_tokens: int = DEFAULT_NON_STREAM_HARD_THINKING_CAP_TOKENS,
        small_max_tokens_threshold: int = DEFAULT_SMALL_MAX_TOKENS_THRESHOLD,
        lightweight_classifier: bool | None = None,
    ) -> ReasoningBudgetPolicyV3:
        """Build a strict policy that NEVER inflates above `client_max_tokens`."""
        if client_max_tokens is not None:
            resolved_max = max(0, int(client_max_tokens))
            client_cap: int | None = resolved_max
        else:
            resolved_max = max(1, int(default_max_tokens))
            client_cap = None

        # Detect disabled reasoning effort (`"none"` or numeric 0).
        thinking_disabled = False
        if isinstance(reasoning_effort, str):
            if reasoning_effort.strip().casefold() in ("none", "off", "disabled", "0"):
                thinking_disabled = True
        elif isinstance(reasoning_effort, (int, float)) and not isinstance(reasoning_effort, bool):
            if float(reasoning_effort) <= 0.0:
                thinking_disabled = True

        hard_cap: int | None = None
        allow_zero = False
        if thinking_disabled:
            hard_cap = 0
            allow_zero = True
        elif requested_thinking_budget is not None:
            req_think = max(0, int(requested_thinking_budget))
            # Never inflate `max_tokens` to accommodate `requested_thinking_budget`;
            # clamp thinking inside the client's ceiling instead.
            hard_cap = min(req_think, resolved_max)
            allow_zero = req_think == 0

        is_lightweight = (
            bool(lightweight_classifier)
            if lightweight_classifier is not None
            else (not stream and not compact and resolved_max <= max(small_max_tokens_threshold, 512))
        )

        # For non-streaming helper calls with moderate budgets (e.g. max_tokens=2112,
        # tool_count=5, sys_len=6378, compact=False), enforce a tight reasoning cap
        # proportional to the client's ceiling so answer/tool-call generation always fits.
        eff_non_stream_hard = max(0, int(non_stream_hard_thinking_cap_tokens))
        if not stream and not compact:
            if resolved_max <= 2500:
                eff_non_stream_hard = min(eff_non_stream_hard, max(0, resolved_max // 4))
            if tool_count > 0 and system_prompt_chars >= 2048 and resolved_max <= 2500:
                eff_non_stream_hard = min(eff_non_stream_hard, DEFAULT_NON_STREAM_HARD_THINKING_CAP_TOKENS)

        return cls(
            max_tokens=resolved_max,
            max_thinking_fraction=max_thinking_fraction,
            min_answer_headroom_tokens=min_answer_headroom_tokens,
            hard_thinking_cap_tokens=hard_cap,
            client_max_tokens=client_cap,
            is_streaming=bool(stream),
            non_stream_max_thinking_fraction=non_stream_max_thinking_fraction,
            non_stream_hard_thinking_cap_tokens=eff_non_stream_hard,
            small_max_tokens_threshold=small_max_tokens_threshold,
            lightweight_classifier=is_lightweight,
            allow_zero_hard_cap=allow_zero,
        )


def resolve_effective_token_budget(
    *,
    client_max_tokens: int | None,
    requested_max_tokens: int | None = None,
    default_max_tokens: int = 4096,
    stream: bool = True,
    requested_thinking_budget: int | None = None,
    reasoning_effort: str | float | None = None,
    tool_count: int = 0,
    system_prompt_chars: int = 0,
    compact: bool = False,
    min_answer_headroom_tokens: int = 512,
    lightweight_classifier: bool | None = None,
) -> TokenBudgetAllocationV3:
    """Resolve effective max_tokens & thinking cap without ever exceeding `client_max_tokens`."""
    raw_requested = (
        max(0, int(requested_max_tokens))
        if requested_max_tokens is not None
        else (max(0, int(client_max_tokens)) if client_max_tokens is not None else max(1, int(default_max_tokens)))
    )
    policy = ReasoningBudgetPolicyV3.for_request(
        client_max_tokens=client_max_tokens,
        default_max_tokens=(raw_requested if raw_requested > 0 else default_max_tokens),
        stream=stream,
        requested_thinking_budget=requested_thinking_budget,
        reasoning_effort=reasoning_effort,
        tool_count=tool_count,
        system_prompt_chars=system_prompt_chars,
        compact=compact,
        min_answer_headroom_tokens=min_answer_headroom_tokens,
        lightweight_classifier=lightweight_classifier,
    )
    if requested_max_tokens is not None and raw_requested < policy.effective_max_tokens():
        policy = ReasoningBudgetPolicyV3(
            max_tokens=raw_requested,
            max_thinking_fraction=policy.max_thinking_fraction,
            min_answer_headroom_tokens=policy.min_answer_headroom_tokens,
            hard_thinking_cap_tokens=policy.hard_thinking_cap_tokens,
            client_max_tokens=policy.client_max_tokens,
            is_streaming=policy.is_streaming,
            non_stream_max_thinking_fraction=policy.non_stream_max_thinking_fraction,
            non_stream_hard_thinking_cap_tokens=policy.non_stream_hard_thinking_cap_tokens,
            small_max_tokens_threshold=policy.small_max_tokens_threshold,
            lightweight_classifier=policy.lightweight_classifier,
            allow_zero_hard_cap=policy.allow_zero_hard_cap,
        )
    eff_max = policy.effective_max_tokens()
    eff_think = policy.effective_thinking_cap()
    clamped = client_max_tokens is not None and raw_requested > eff_max
    if clamped:
        reason = "clamped_to_client_max_tokens"
    elif policy.lightweight_classifier:
        reason = "non_stream_lightweight_classifier_cap"
    elif not policy.is_streaming:
        reason = "non_stream_reasoning_cap"
    else:
        reason = "streaming_standard_policy"
    return TokenBudgetAllocationV3(
        effective_max_tokens=eff_max,
        effective_thinking_cap=eff_think,
        reserved_answer_headroom=max(0, eff_max - eff_think),
        client_max_tokens=(max(0, int(client_max_tokens)) if client_max_tokens is not None else None),
        is_streaming=policy.is_streaming,
        lightweight_classifier=policy.lightweight_classifier,
        clamped_from_requested_max=clamped,
        reason=reason,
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
    action: Literal[
        "continue",
        "close_thinking_now",
        "abort_repetition_loop",
        "stop_max_tokens_reached",
    ]
    thinking_tokens_used: int
    answer_tokens_used: int
    thinking_budget_remaining: int
    forced_transition_tokens: tuple[int, ...]
    loop_verdict: LoopDetectionVerdict | None
    reason: str
    total_tokens_used: int = 0
    total_budget_remaining: int = 0


class TokenBudgetReasoningGovernorV3:
    """Keep completion-wide token counts, strict `max_tokens` ceiling, and repetition history."""

    def __init__(
        self,
        policy: ReasoningBudgetPolicyV3,
        *,
        thinking_start_token_id: int | None = None,
        end_message_token_id: int | None = None,
        next_block_prefix_token_ids: Sequence[int] = (),
    ) -> None:
        self._policy = policy
        self._effective_max_tokens = policy.effective_max_tokens()
        self._thinking_cap = min(policy.effective_thinking_cap(), self._effective_max_tokens)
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
        self._control_tokens = 0
        self._forced_closures = 0
        self._loop_aborts = 0
        self._max_tokens_stops = 0
        self._overflow_tokens_clamped = 0

    @property
    def effective_max_tokens(self) -> int:
        return self._effective_max_tokens

    @property
    def effective_thinking_cap(self) -> int:
        return self._thinking_cap

    @property
    def total_tokens_used(self) -> int:
        return self._thinking_tokens + self._answer_tokens + self._control_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(0, self._effective_max_tokens - self.total_tokens_used)

    @property
    def should_stop(self) -> bool:
        return self.total_tokens_used >= self._effective_max_tokens

    def trim_tokens_to_budget(self, token_ids: Sequence[int]) -> tuple[int, ...]:
        """Clip a speculative/verify chunk so combined emitted tokens never exceed `effective_max_tokens`."""
        rem = self.remaining_tokens
        if rem <= 0:
            return ()
        return tuple(token_ids[:rem])

    def clamp_reported_usage(self, output_tokens: int) -> int:
        """Clamp reported usage strictly within `effective_max_tokens`."""
        return min(max(0, int(output_tokens)), self._effective_max_tokens)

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
        as thinking or answer content, but still count toward the hard
        `effective_max_tokens` ceiling so combined output never exceeds
        `client_max_tokens`. Feed each decode step to stop at the cap.
        """
        if in_thinking_override is not None and in_thinking_override != self.in_thinking_block:
            self._start_block(in_thinking_override)

        total_used = self.total_tokens_used
        for idx, token in enumerate(token_ids):
            if total_used >= self._effective_max_tokens:
                self._overflow_tokens_clamped += len(token_ids) - idx
                break
            total_used += 1
            if token == self._thinking_start:
                self._control_tokens += 1
                if not self.in_thinking_block:
                    self._start_block(True)
                continue
            if token == self._end_message:
                self._control_tokens += 1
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
        action: Literal[
            "continue",
            "close_thinking_now",
            "abort_repetition_loop",
            "stop_max_tokens_reached",
        ]
        transition: tuple[int, ...] = ()
        total_used = self.total_tokens_used
        total_remaining = max(0, self._effective_max_tokens - total_used)
        remaining_thinking = min(total_remaining, max(0, self._thinking_cap - self._thinking_tokens))

        if total_used >= self._effective_max_tokens:
            self._max_tokens_stops += 1
            action = "stop_max_tokens_reached"
            reason = "max_tokens_ceiling_reached"
        elif loop.is_looping:
            self._loop_aborts += 1
            action = "abort_repetition_loop"
            reason = "exact_repetition_at_stream_tail"
        elif self.in_thinking_block and remaining_thinking == 0 and not self._transition_requested:
            self._transition_requested = True
            self._forced_closures += 1
            action = "close_thinking_now"
            transition = self._transition[:total_remaining]
            reason = "thinking_budget_exhausted"
        else:
            action = "continue"
            reason = ""

        return ReasoningStepDirective(
            action,
            self._thinking_tokens,
            self._answer_tokens,
            remaining_thinking,
            transition,
            loop if loop.is_looping else None,
            reason,
            total_used,
            total_remaining,
        )

    def stats(self) -> dict[str, int]:
        """Return token usage, ceilings, and emitted interventions for this completion."""
        return {
            "thinking_tokens_used": self._thinking_tokens,
            "answer_tokens_used": self._answer_tokens,
            "control_tokens_used": self._control_tokens,
            "total_tokens_used": self.total_tokens_used,
            "effective_max_tokens": self._effective_max_tokens,
            "effective_thinking_cap": self._thinking_cap,
            "forced_thinking_closures": self._forced_closures,
            "repetition_loop_aborts": self._loop_aborts,
            "max_tokens_stops": self._max_tokens_stops,
            "overflow_tokens_clamped": self._overflow_tokens_clamped,
        }
