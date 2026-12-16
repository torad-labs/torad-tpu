"""Self-healing context headroom and last-resort compaction overrun trimming.

Prevents conversation compaction from failing with HTTP 400 or truncating mid-summary:
  1. Reports an advertised window on `/v1/models` below the configured physical limit,
     leaving room for the compaction prompt and its generated summary.
  2. If a genuine Claude Code compaction request *still* exceeds `max_context - output_reserve`
     (e.g. a huge tool dump right at the context boundary), trims the newest middle turn groups
     (those right before the compaction prompt) so `[leading system, *surviving groups]` stays
     byte- and token-identical to the history the session already has in its KV prefix cache.
     Dropping the oldest groups instead would change the very first rendered message after the
     system prompt and force a cold re-prefill of the whole conversation. Trimming keeps
     tool_call/tool_result groups atomic, inserts a compact digest of the omitted messages
     before the untouched compaction prompt, and returns a prompt that fits the budget. A compaction that cannot be
     made to fit raises `CompactionBudgetExceeded` instead of being served truncated.
     Normal non-compaction turns are never modified silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

BLOCKSPEC_PAGE_SIZE = 1024
DEFAULT_PHYSICAL_MAX_CONTEXT: int = 442_368  # 432 * 1024 tokens (400K + 32K compaction headroom)
DEFAULT_ADVERTISED_CONTEXT: int = 409_600  # 400 * 1024 tokens
MIN_CONTEXT_FOR_HEADROOM: int = 327_680
DEFAULT_COMPACTION_HEADROOM: int = 32_768  # 32 * 1024 tokens
DEFAULT_COMPACTION_OUTPUT_RESERVE: int = 16_384  # 16K output tokens reserved for summary
_OMISSION_ACK = "Understood."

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


class CompactionBudgetExceeded(ValueError):
    """A compaction request cannot be trimmed to `max_context - output_reserve` tokens."""

    def __init__(self, *, prompt_tokens: int, budget_tokens: int, max_context: int) -> None:
        self.prompt_tokens = int(prompt_tokens)
        self.budget_tokens = int(budget_tokens)
        self.max_context = int(max_context)
        super().__init__(
            f"compaction prompt is too long: {self.prompt_tokens} tokens cannot be trimmed to the "
            f"{self.budget_tokens}-token budget ({self.max_context} context minus "
            f"{self.max_context - self.budget_tokens} reserved for the summary)"
        )


def resolve_advertised_context(
    physical_max_context: int,
    advertised_context: Optional[int] = None,
) -> int:
    """Resolve the context window advertised on `/v1/models` against physical engine capacity."""
    phys = max(1, int(physical_max_context))
    if advertised_context is not None and int(advertised_context) > 0:
        return min(phys, int(advertised_context))
    if phys >= MIN_CONTEXT_FOR_HEADROOM:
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


def _summarize_omitted_tail_groups(
    omitted_groups: Sequence[Sequence[dict[str, Any]]],
    *,
    max_chars: int = 1200,
) -> str:
    """Build a compact plain-text digest of omitted trailing groups for the compaction prompt."""
    entries: list[str] = []
    budget = max(160, int(max_chars))
    used = 0
    for grp in omitted_groups:
        for msg in grp:
            role = str(msg.get("role", "unknown"))
            tool_names: list[str] = []
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn = tc.get("function")
                        if isinstance(fn, dict) and fn.get("name"):
                            tool_names.append(str(fn["name"]))
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("name"):
                        tool_names.append(str(item["name"]))
            txt = " ".join(_extract_message_text(msg).split())
            snippet = txt[:140] + ("..." if len(txt) > 140 else "")
            label = f"{role}({','.join(tool_names)})" if tool_names else role
            line = f"- {label}: {snippet}" if snippet else f"- {label}"
            if used + len(line) + 1 > budget:
                entries.append("- ... (additional omitted trailing messages)")
                return "\n".join(entries)
            entries.append(line)
            used += len(line) + 1
    return "\n".join(entries)


def fit_compaction_messages_to_budget(
    messages: Sequence[dict[str, Any]],
    *,
    encode_fn: Callable[[Sequence[dict[str, Any]]], list[int]],
    max_context: int,
    output_reserve: int = DEFAULT_COMPACTION_OUTPUT_RESERVE,
) -> CompactionFitResult:
    """Encode `messages`; if a compaction request exceeds budget, trim trailing middle turns.

    Normal (non-compaction) requests and compactions that already fit within
    `max_context - output_reserve` are returned untouched with zero overhead.

    An over-budget compaction drops the fewest atomic groups taken from the end of the middle
    (immediately before the compaction prompt), so `[leading, *surviving groups]` is an exact
    prefix of the original messages and therefore of the original rendered prompt and tokens.
    A note with a digest of the omitted messages is inserted between the surviving history and
    the compaction prompt as separate synthetic messages; neither side is modified, and roles
    are chosen so user/assistant turns keep alternating. The returned prompt is always `<= max_context - output_reserve` tokens; when no
    trim can achieve that, `CompactionBudgetExceeded` is raised and nothing is served.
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

    def _too_long() -> CompactionBudgetExceeded:
        return CompactionBudgetExceeded(
            prompt_tokens=orig_n, budget_tokens=target_budget, max_context=max_ctx
        )

    leading, groups, tail = partition_compaction_messages(orig_msgs)
    n_groups = len(groups)
    if n_groups == 0:
        raise _too_long()

    def _assemble(drop_k: int, *, include_digest: bool = True) -> tuple[list[dict[str, Any]], int]:
        keep_n = max(0, n_groups - drop_k)
        omitted = groups[keep_n:]
        dropped_msgs = sum(len(g) for g in omitted)
        # Surviving history is passed through untouched so its rendering and tokens stay identical.
        out: list[dict[str, Any]] = list(leading)
        for g in groups[:keep_n]:
            out.extend(g)
        if dropped_msgs == 0:
            out.extend(tail)
            return out, 0
        digest = _summarize_omitted_tail_groups(omitted) if include_digest else ""
        digest_block = f"\n<omitted_tail_digest>\n{digest}\n</omitted_tail_digest>" if digest else ""
        note_text = (
            f"[Note: {dropped_msgs} conversation messages just before the summary request were "
            f"omitted to fit the {max_ctx}-token context window; summarize the conversation "
            f"completely.{digest_block}]"
        )
        # The surviving history and the tail are passed through untouched. The notice is its own
        # synthetic message(s), with roles chosen so user/assistant turns still alternate on both
        # sides of it (a plain `user` neighbour on either side needs an `assistant` between).
        prev_is_user = bool(out) and str(out[-1].get("role", "")) == "user"
        tail_is_user = bool(tail) and str(tail[0].get("role", "")) == "user"
        ack = {"role": "assistant", "content": _OMISSION_ACK}
        if tail_is_user:
            out.extend([{"role": "assistant", "content": note_text}] if prev_is_user
                       else [{"role": "user", "content": note_text}, ack])
        else:
            out.extend([ack, {"role": "user", "content": note_text}] if prev_is_user
                       else [{"role": "user", "content": note_text}])
        out.extend(tail)
        return out, dropped_msgs

    # Binary search the minimum `drop_k` in [1..n_groups] such that encoded tokens <= target_budget.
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

    if best_msgs is None or best_toks is None:
        # Dropping every middle group with a digest still overflows; the digest itself may be what
        # tips it over, so try the bare note once before giving up.
        cand_msgs, dropped_cnt = _assemble(n_groups, include_digest=False)
        cand_toks = encode_fn(cand_msgs)
        if len(cand_toks) > target_budget:
            raise _too_long()
        best_msgs, best_toks, best_dropped = cand_msgs, cand_toks, dropped_cnt

    return CompactionFitResult(
        messages=best_msgs,
        prompt_tokens=best_toks,
        trimmed_messages=best_dropped,
        original_tokens=orig_n,
        is_compaction=True,
    )


__all__ = [
    "COMPACT_MARKERS",
    "CompactionBudgetExceeded",
    "CompactionFitResult",
    "DEFAULT_ADVERTISED_CONTEXT",
    "DEFAULT_COMPACTION_HEADROOM",
    "DEFAULT_COMPACTION_OUTPUT_RESERVE",
    "DEFAULT_PHYSICAL_MAX_CONTEXT",
    "MIN_CONTEXT_FOR_HEADROOM",
    "fit_compaction_messages_to_budget",
    "is_compaction_request",
    "partition_compaction_messages",
    "resolve_advertised_context",
]
