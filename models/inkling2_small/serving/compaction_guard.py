"""Self-healing context headroom and last-resort compaction overrun trimming.

Prevents conversation compaction from failing with HTTP 400 or truncating mid-summary:
  1. Separates `physical_max_context` (default `327,680` = `320 * 1024`, zero extra HBM
     and zero extra compute below 294K) from `advertised_context` (`294,912` = `288 * 1024`
     reported on `/v1/models`), giving every client a guaranteed 32K physical landing strip
     for compaction prompts and 6K-10K summaries.
  2. If a genuine Claude Code compaction request *still* exceeds `max_context - output_reserve`
     (e.g. a huge tool dump right at the context boundary), cleanly trims the oldest middle
     turn groups (preserving system instructions, tool_call/tool_result pairing, recent turns,
     and the compaction prompt) so the compaction succeeds instead of failing in a 400 loop.
     Normal non-compaction turns are never modified silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

DEFAULT_PHYSICAL_MAX_CONTEXT: int = 442_368  # 432 * 1024 tokens (400K + 32K compaction headroom)
DEFAULT_ADVERTISED_CONTEXT: int = 409_600  # 400 * 1024 tokens
DEFAULT_COMPACTION_HEADROOM: int = 32_768  # 32 * 1024 tokens
DEFAULT_COMPACTION_OUTPUT_RESERVE: int = 16_384  # 16K output tokens reserved for summary

# Verbatim Claude Code compaction/summarization instructions (matched against system
# prompts and the final message ONLY when its role is "user", never older messages).
COMPACT_MARKERS: tuple[str, ...] = (
    "tasked with summarizing conversations",
    "your task is to create a detailed summary of this conversation",
    "your task is to create a detailed summary of the conversation",
    "your task is to create a detailed summary of the recent portion",
    "summarize this portion of a claude code session transcript",
)


@dataclass(frozen=True)
class CompactionFitResult:
    """Result of checking (and if needed trimming) a prompt against `max_context`."""

    messages: list[dict[str, Any]]
    prompt_tokens: list[int]
    trimmed_messages: int
    original_tokens: int
    is_compaction: bool


def resolve_advertised_context(
    physical_max_context: int,
    advertised_context: Optional[int] = None,
) -> int:
    """Resolve the context window advertised on `/v1/models` against physical engine capacity."""
    phys = max(1, int(physical_max_context))
    if advertised_context is not None and int(advertised_context) > 0:
        return min(phys, int(advertised_context))
    if phys >= 327_680:
        return phys - DEFAULT_COMPACTION_HEADROOM
    return phys


def _extract_message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ptype = item.get("type", "text")
                if ptype in ("text", "input_text"):
                    txt = item.get("text")
                    if isinstance(txt, str) and txt:
                        parts.append(txt)
        return "\n".join(parts)
    return ""


def is_compaction_request(messages: Sequence[dict[str, Any]]) -> bool:
    """Detect a Claude Code compaction/summarization turn via positive markers only.

    Checks `system`/`developer` messages plus the *final* message strictly when its role
    is `"user"` (never walking backwards into history, so re-seeded compaction summaries
    and tool-result turns can never false-positive).
    """
    if not messages:
        return False
    chunks: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        if role in ("system", "developer"):
            txt = _extract_message_text(m)
            if txt:
                chunks.append(txt)
    last = messages[-1]
    if isinstance(last, dict) and str(last.get("role", "")) == "user":
        txt = _extract_message_text(last)
        if txt:
            chunks.append(txt)
    if not chunks:
        return False
    hay = "\n".join(chunks).lower()
    for marker in COMPACT_MARKERS:
        if marker in hay:
            return True
    return False


def _has_tool_use_blocks(msg: dict[str, Any]) -> bool:
    """Return True if an assistant message issues OpenAI `tool_calls` or Anthropic `tool_use` blocks."""
    if msg.get("tool_calls"):
        return True
    content = msg.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                return True
    return False


def _is_tool_result_message(msg: dict[str, Any]) -> bool:
    """Return True if `msg` is an OpenAI `tool` message or an Anthropic `user` `tool_result` message."""
    role = str(msg.get("role", ""))
    if role == "tool":
        return True
    if role == "user":
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    return True
    return False


def _merge_note_into_user_message(note_text: str, msg: dict[str, Any]) -> dict[str, Any]:
    """Prepend `note_text` into a shallow copy of a `user` message without creating consecutive users."""
    content = msg.get("content")
    if isinstance(content, str):
        merged_content: Any = f"{note_text}\n\n{content}" if content else note_text
    elif isinstance(content, list):
        has_tool_result = any(
            isinstance(item, dict) and item.get("type") == "tool_result" for item in content
        )
        note_block = {"type": "text", "text": note_text}
        if has_tool_result:
            # Keep Anthropic tool_result blocks at the start of the user message, followed by the note.
            merged_content = [*content, note_block]
        else:
            merged_content = [note_block, *content]
    else:
        merged_content = note_text
    return {**msg, "content": merged_content}


def partition_compaction_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split `messages` into `(leading_system, atomic_middle_groups, final_tail)`.

    Every `assistant` message with OpenAI `tool_calls` or Anthropic `tool_use` content blocks
    is grouped atomically with all immediately following OpenAI `tool` or Anthropic `user`
    `tool_result` messages so trimming never orphans a `tool_call_id` or `tool_result`.
    The final message (and its whole tool turn if it is a tool result) stays in `final_tail`.
    """
    msgs = [m for m in messages if isinstance(m, dict)]
    n = len(msgs)
    if n <= 1:
        return list(msgs), [], []

    lead_end = 0
    while lead_end < n - 1 and str(msgs[lead_end].get("role", "")) in ("system", "developer"):
        lead_end += 1

    leading = msgs[:lead_end]
    tail = [msgs[-1]]
    middle_raw = msgs[lead_end : n - 1]

    groups: list[list[dict[str, Any]]] = []
    i = 0
    m_len = len(middle_raw)
    while i < m_len:
        cur = middle_raw[i]
        role = str(cur.get("role", ""))
        grp = [cur]
        i += 1
        # Keep assistant tool-call / tool_use turns atomic with their immediately following
        # OpenAI `tool` or Anthropic `user` `tool_result` messages.
        if role == "assistant" and _has_tool_use_blocks(cur):
            while i < m_len and _is_tool_result_message(middle_raw[i]):
                grp.append(middle_raw[i])
                i += 1
        groups.append(grp)

    if groups and _is_tool_result_message(tail[0]) and _has_tool_use_blocks(groups[-1][0]):
        tail = groups.pop() + tail
    return leading, groups, tail


def fit_compaction_messages_to_budget(
    messages: Sequence[dict[str, Any]],
    *,
    encode_fn: Callable[[Sequence[dict[str, Any]]], list[int]],
    max_context: int,
    output_reserve: int = DEFAULT_COMPACTION_OUTPUT_RESERVE,
) -> CompactionFitResult:
    """Encode `messages`; if a compaction request exceeds budget, trim oldest middle turns.

    Normal (non-compaction) requests and compactions that already fit within
    `max_context - output_reserve` are returned untouched with zero overhead.
    """
    orig_msgs = list(messages)
    orig_tokens = encode_fn(orig_msgs)
    orig_n = len(orig_tokens)
    max_ctx = max(1, int(max_context))
    # Cap reserve so small unit-test max_context values remain sensible.
    eff_reserve = min(max(1, int(output_reserve)), max(1, max_ctx // 4))
    target_budget = max(1, max_ctx - eff_reserve)

    is_compact = is_compaction_request(orig_msgs)
    if orig_n <= target_budget or not is_compact:
        return CompactionFitResult(
            messages=orig_msgs,
            prompt_tokens=orig_tokens,
            trimmed_messages=0,
            original_tokens=orig_n,
            is_compaction=is_compact,
        )

    leading, groups, tail = partition_compaction_messages(orig_msgs)
    n_groups = len(groups)
    if n_groups == 0:
        return CompactionFitResult(
            messages=orig_msgs,
            prompt_tokens=orig_tokens,
            trimmed_messages=0,
            original_tokens=orig_n,
            is_compaction=True,
        )

    def _assemble(drop_k: int) -> tuple[list[dict[str, Any]], int]:
        dropped_msgs = sum(len(g) for g in groups[:drop_k])
        out: list[dict[str, Any]] = list(leading)
        rest: list[dict[str, Any]] = []
        for g in groups[drop_k:]:
            rest.extend(g)
        rest.extend(tail)
        if dropped_msgs > 0:
            note_text = (
                f"[Note: {dropped_msgs} earliest conversation messages were trimmed "
                f"to fit the {max_ctx}-token compaction window; summarize the remaining "
                f"conversation below completely.]"
            )
            if rest and str(rest[0].get("role", "")) == "user":
                # Merge the trim notice into the first surviving user message so we never
                # produce consecutive `user` messages under Anthropic alternating-role rules.
                out.append(_merge_note_into_user_message(note_text, rest[0]))
                out.extend(rest[1:])
            else:
                out.append({"role": "user", "content": note_text})
                out.extend(rest)
        else:
            out.extend(rest)
        return out, dropped_msgs

    # Binary search minimum `drop_k` in [1..n_groups] such that encoded tokens <= target_budget.
    lo = 1
    hi = n_groups
    best_msgs: Optional[list[dict[str, Any]]] = None
    best_toks: Optional[list[int]] = None
    best_dropped = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        cand_msgs, dropped_cnt = _assemble(mid)
        cand_toks = encode_fn(cand_msgs)
        if len(cand_toks) <= target_budget:
            best_msgs = cand_msgs
            best_toks = cand_toks
            best_dropped = dropped_cnt
            hi = mid - 1
        else:
            lo = mid + 1

    if best_msgs is not None and best_toks is not None:
        return CompactionFitResult(
            messages=best_msgs,
            prompt_tokens=best_toks,
            trimmed_messages=best_dropped,
            original_tokens=orig_n,
            is_compaction=True,
        )

    # Even dropping all middle groups exceeded target_budget; return the shortest assembled
    # prompt if it at least fits within hard `max_ctx - 1`, else return original for clean 400.
    min_msgs, min_dropped = _assemble(n_groups)
    min_toks = encode_fn(min_msgs)
    if len(min_toks) < max_ctx:
        return CompactionFitResult(
            messages=min_msgs,
            prompt_tokens=min_toks,
            trimmed_messages=min_dropped,
            original_tokens=orig_n,
            is_compaction=True,
        )
    return CompactionFitResult(
        messages=orig_msgs,
        prompt_tokens=orig_tokens,
        trimmed_messages=0,
        original_tokens=orig_n,
        is_compaction=True,
    )


__all__ = [
    "COMPACT_MARKERS",
    "CompactionFitResult",
    "DEFAULT_ADVERTISED_CONTEXT",
    "DEFAULT_COMPACTION_OUTPUT_RESERVE",
    "DEFAULT_PHYSICAL_MAX_CONTEXT",
    "fit_compaction_messages_to_budget",
    "is_compaction_request",
    "partition_compaction_messages",
    "resolve_advertised_context",
]
