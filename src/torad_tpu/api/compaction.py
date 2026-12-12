# cython: annotation_typing=False
"""Context advisories and tool-pair-safe conversation compaction boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index
from threading import Lock
from typing import Any


_INSTRUCTION_ROLES = ("system", "developer")
_UNIT_START_ROLES = ("user", "assistant", *_INSTRUCTION_ROLES)
_URGENCIES = ("none", "soft_compact_soon", "hard_compact_now", "over_limit")


@dataclass(frozen=True)
class CompactionAdvisoryV3:
    prompt_tokens: int
    advertised_context: int
    hard_max_context: int
    utilization_ratio: float
    remaining_headroom_tokens: int
    urgency: str
    compaction_recommended: bool
    safe_cut_message_index: int | None
    preserved_leading_system_count: int
    preserved_tail_message_count: int


def _leading_count(messages: Sequence[Mapping[str, Any]]) -> int:
    for position, message in enumerate(messages):
        if message.get("role") not in _INSTRUCTION_ROLES:
            return position
    return len(messages)


def _blocks(value: Any) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return ()


def _tool_marks(message: Mapping[str, Any], role: Any) -> tuple[bool, bool, list[str]]:
    """Return call/result markers and any usable correlation IDs."""
    invokes = False
    responds = role == "tool"
    ids: list[str] = []

    def add(identifier: Any) -> None:
        if isinstance(identifier, str) and identifier:
            ids.append(identifier)

    if role == "assistant":
        calls = message.get("tool_calls")
        invokes = bool(calls)
        for call in _blocks(calls):
            if isinstance(call, Mapping):
                add(call.get("id") or call.get("call_id"))
        for block in _blocks(message.get("content")):
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                invokes = True
                add(block.get("id"))
    elif responds:
        add(message.get("tool_call_id"))
    elif role == "user":
        for block in _blocks(message.get("content")):
            if isinstance(block, Mapping) and block.get("type") == "tool_result":
                responds = True
                add(block.get("tool_use_id"))
    return invokes, responds, ids


def _choose_cut(
    messages: Sequence[Mapping[str, Any]],
    leading: int,
    ratio: float,
    *,
    require_user_boundary: bool = False,
) -> int | None:
    last = len(messages)
    if last - leading < 2:
        return None

    allowed_starts = ("user", *_INSTRUCTION_ROLES) if require_user_boundary else _UNIT_START_ROLES
    anchors: dict[str, int] = {}
    spans: dict[int, int] = {}
    starts: set[int] = set()
    adjacent_call = None
    last_removable_boundary = last
    for position in range(leading, last):
        message = messages[position]
        role = message.get("role")
        invokes, responds, ids = _tool_marks(message, role)
        if role in _INSTRUCTION_ROLES:
            # Preserve late instructions verbatim as the proactive cache does.
            last_removable_boundary = min(last_removable_boundary, position)
        if role in allowed_starts and not responds:
            starts.add(position)

        for identifier in ids:
            anchor = anchors.setdefault(identifier, position)
            if anchor < position:
                spans[anchor] = position
        if invokes:
            adjacent_call = position
        elif responds and adjacent_call is not None:
            # Be conservative even when adjacent wire records omit IDs.
            spans[adjacent_call] = position
        else:
            adjacent_call = None

    desired = last - (last - leading) * ratio
    blocked_through = leading
    best = None
    best_distance = float("inf")
    for position in range(leading, min(last, last_removable_boundary + 1)):
        if position > blocked_through and position in starts:
            distance = abs(position - desired)
            if distance < best_distance:
                # Walking forward breaks ties by preserving more history.
                best, best_distance = position, distance
        blocked_through = max(blocked_through, spans.get(position, position))
    return best


class ConversationCompactionAdvisorV3:
    """Advise a middle-history replacement, not a mutation of the transcript.

    Keep messages[:leading] verbatim, replace messages[leading:cut] with a
    checkpoint, and keep messages[cut:] verbatim. Tool IDs close spans across
    intervening messages; adjacent calls and results stay grouped even when
    correlation metadata is missing.
    """

    def __init__(
        self,
        *,
        advertised_context: int = 294_912,
        hard_max_context: int = 327_680,
        soft_utilization_ratio: float = 0.80,
        hard_utilization_ratio: float = 0.92,
        default_keep_tail_ratio: float = 0.35,
    ) -> None:
        self.advertised_context = index(advertised_context)
        self.hard_max_context = index(hard_max_context)
        if not 0 < self.advertised_context <= self.hard_max_context:
            raise ValueError("context must satisfy 0 < advertised_context <= hard_max_context")
        if not 0 <= soft_utilization_ratio <= hard_utilization_ratio <= 1:
            raise ValueError("utilization thresholds must be ordered ratios within [0, 1]")
        if not 0 <= default_keep_tail_ratio <= 1:
            raise ValueError("default_keep_tail_ratio must be in [0, 1]")
        self._soft = soft_utilization_ratio
        self._hard = hard_utilization_ratio
        self._keep = default_keep_tail_ratio
        self._lock = Lock()
        self._counts = dict.fromkeys(_URGENCIES, 0)
        self._cutpoints = 0

    def find_atomic_cutpoint(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        keep_tail_ratio: float | None = None,
        require_user_boundary: bool = False,
    ) -> tuple[int | None, int, int]:
        """Choose the safe cut closest to the desired non-system tail length."""
        ratio = self._keep if keep_tail_ratio is None else keep_tail_ratio
        if not 0 <= ratio <= 1:
            raise ValueError("keep_tail_ratio must be in [0, 1]")
        leading = _leading_count(messages)
        cut = _choose_cut(messages, leading, ratio, require_user_boundary=require_user_boundary)
        return cut, leading, len(messages) - (cut if cut is not None else leading)

    def evaluate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        prompt_tokens: int,
        reserved_output_tokens: int | None = None,
        require_user_boundary: bool = False,
    ) -> CompactionAdvisoryV3:
        raw_reserved = min(4096, self.advertised_context // 20) if reserved_output_tokens is None else reserved_output_tokens
        prompt, reserved = index(prompt_tokens), index(raw_reserved)
        if isinstance(prompt_tokens, bool) or isinstance(raw_reserved, bool) or min(prompt, reserved) < 0:
            raise ValueError("prompt and reserved output tokens must be non-negative")
        ratio = prompt / self.advertised_context
        effective_tokens = prompt + reserved
        if prompt >= self.hard_max_context or effective_tokens > self.hard_max_context:
            urgency = "over_limit"
        elif prompt >= self.advertised_context or effective_tokens >= self.advertised_context or ratio >= self._hard:
            urgency = "hard_compact_now"
        elif ratio >= self._soft:
            urgency = "soft_compact_soon"
        else:
            urgency = "none"

        recommended = urgency != "none"
        if recommended:
            cut, leading, tail = self.find_atomic_cutpoint(
                messages, require_user_boundary=require_user_boundary,
            )
        else:
            leading = _leading_count(messages)
            cut, tail = None, len(messages) - leading

        with self._lock:
            self._counts[urgency] += 1
            self._cutpoints += cut is not None
        return CompactionAdvisoryV3(
            prompt, self.advertised_context, self.hard_max_context, ratio,
            max(0, self.advertised_context - prompt - reserved), urgency,
            recommended, cut, leading, tail,
        )

    @staticmethod
    def format_advisory_headers(advisory: CompactionAdvisoryV3) -> dict[str, str]:
        headers = {
            "X-Torad-Context-Utilization": str(advisory.utilization_ratio),
            "X-Torad-Context-Headroom-Tokens": str(advisory.remaining_headroom_tokens),
            "X-Torad-Compaction-Urgency": advisory.urgency,
        }
        if advisory.compaction_recommended:
            headers["X-Torad-Compaction-Recommended"] = "true"
            if advisory.safe_cut_message_index is not None:
                headers["X-Torad-Safe-Cut-Message-Index"] = str(advisory.safe_cut_message_index)
        return headers

    def stats(self) -> dict[str, Any]:
        with self._lock:
            evaluations = sum(self._counts.values())
            return {
                "evaluations": evaluations,
                "recommendations": evaluations - self._counts["none"],
                "safe_cutpoints": self._cutpoints,
                "urgency_counts": self._counts.copy(),
            }
