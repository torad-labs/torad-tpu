"""Withhold only decoded text that could still complete a stop sequence."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class StopHoldbackResult:
    safe_to_emit: str
    stopped: bool
    matched_stop_sequence: str | None
    held_back_len: int


_EMPTY = StopHoldbackResult("", False, None, 0)


@dataclass
class _Prefix:
    depth: int
    edges: dict[str, int] = field(default_factory=dict)
    failure: int = 0
    output: str | None = None


def _advance(nodes: list[_Prefix], state: int, char: str) -> int:
    while True:
        target = nodes[state].edges.get(char)
        if target is not None:
            return target
        if not state:
            return 0
        state = nodes[state].failure


def _compile(stops: Sequence[str]) -> tuple[list[_Prefix], int]:
    """Build Aho–Corasick failure links for overlaps across arbitrary chunks."""
    nodes = [_Prefix(0)]
    longest = 0
    for stop in stops:
        if not isinstance(stop, str):
            raise TypeError("stop sequences must be strings")
        if not stop:
            continue
        longest = max(longest, len(stop))
        state = 0
        for char in stop:
            parent = nodes[state]
            target = parent.edges.get(char)
            if target is None:
                target = len(nodes)
                parent.edges[char] = target
                nodes.append(_Prefix(parent.depth + 1))
            state = target
        nodes[state].output = stop  # Duplicates land at the same node.

    queue = deque(nodes[0].edges.values())
    while queue:
        parent = nodes[queue.popleft()]
        for char, target in parent.edges.items():
            node = nodes[target]
            node.failure = _advance(nodes, parent.failure, char)
            # A terminal at this node is longer than any failure-link match.
            if node.output is None:
                node.output = nodes[node.failure].output
            queue.append(target)
    return nodes, longest


class StreamingStopSequenceHoldbackV3:
    """Filter decoded Unicode text one stream at a time.

    Each push chooses the earliest start among full matches already available,
    then the longest match at that start. A complete short stop is never held
    back for a longer one that might arrive in a later delta. A flush is terminal
    like EOS, but does not report a stop match.
    """

    def __init__(self, stop_sequences: Sequence[str] = ()) -> None:
        if isinstance(stop_sequences, str):
            stop_sequences = (stop_sequences,)
        self._nodes, self._max_stop_len = _compile(stop_sequences)
        self._state = 0
        # Retain chunks rather than repeatedly copying a growing partial match.
        self._held: deque[str] = deque()
        self._terminal: StopHoldbackResult | None = None

    def _take_prefix(self, size: int) -> str:
        if not size:
            return ""
        first = self._held.popleft()
        if len(first) >= size:
            if len(first) == size:
                return first
            self._held.appendleft(first[size:])
            return first[:size]

        parts = [first]
        remaining = size - len(first)
        while remaining:
            chunk = self._held.popleft()
            if len(chunk) > remaining:
                self._held.appendleft(chunk[remaining:])
                parts.append(chunk[:remaining])
                break
            parts.append(chunk)
            remaining -= len(chunk)
        return "".join(parts)

    def push(self, text_delta: str) -> StopHoldbackResult:
        if self._terminal is not None:
            return self._terminal
        if not isinstance(text_delta, str):
            raise TypeError("text_delta must be decoded text")
        if not self._max_stop_len:
            return StopHoldbackResult(text_delta, False, None, 0)

        nodes = self._nodes
        state = self._state
        prior = nodes[state].depth
        if not text_delta:
            return StopHoldbackResult("", False, None, prior)

        winner = None
        best_start = 0
        max_length = self._max_stop_len
        for end, char in enumerate(text_delta, start=prior + 1):
            state = _advance(nodes, state, char)
            candidate = nodes[state].output
            if candidate is not None:
                start = end - len(candidate)
                if winner is None or start < best_start or (start == best_start and len(candidate) > len(winner)):
                    winner, best_start = candidate, start
            if winner is not None and end - best_start >= max_length:
                # No unread character can finish a competing earlier match.
                break

        self._held.append(text_delta)
        if winner is not None:
            safe = self._take_prefix(best_start)
            self._held.clear()
            self._state = 0
            self._terminal = StopHoldbackResult("", True, winner, 0)
            return StopHoldbackResult(safe, True, winner, 0) if safe else self._terminal

        self._state = state
        hold = nodes[state].depth
        return StopHoldbackResult(self._take_prefix(prior + len(text_delta) - hold), False, None, hold)

    def flush_final(self) -> StopHoldbackResult:
        """Release a remaining false alarm at EOS; never emit a matched stop."""
        if self._terminal is not None:
            return self._terminal
        held = "".join(self._held)
        self._held.clear()
        self._state = 0
        self._terminal = _EMPTY
        return StopHoldbackResult(held, False, None, 0) if held else _EMPTY
