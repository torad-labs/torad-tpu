"""Plan Anthropic cache-control prefixes and partition prompt usage by TTL."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from operator import index
from typing import Any


_TTL_SECONDS = {"5m": 300.0, "1h": 3600.0}
_DEFAULT_TTL_SECONDS = _TTL_SECONDS["5m"]
_MAX_BREAKPOINTS = 4


@dataclass(frozen=True)
class CacheBreakpointSpecV3:
    index: int
    scope: str
    ttl_label: str
    ttl_seconds: float
    prefix_messages: tuple[dict[str, Any], ...]
    include_tools: bool
    # Number of wire tools in the prefix, including the marked tool itself.
    tool_prefix_count: int = 0


@dataclass(frozen=True)
class ResolvedBreakpointTokenPlanV3:
    breakpoints: tuple[tuple[int, float, str], ...]
    effective_session_ttl_seconds: float


@dataclass(frozen=True)
class AnthropicCacheUsageBreakdownV3:
    input_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    ephemeral_5m_input_tokens: int
    ephemeral_1h_input_tokens: int

    def to_anthropic_usage_dict(self, output_tokens: int) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation": {
                "ephemeral_5m_input_tokens": self.ephemeral_5m_input_tokens,
                "ephemeral_1h_input_tokens": self.ephemeral_1h_input_tokens,
            },
            "output_tokens": _nonnegative(output_tokens, "output_tokens"),
        }


def _nonnegative(value: int, name: str) -> int:
    value = index(value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _wire_items(raw: Any, name: str) -> Sequence[Any]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    return raw


def _marker_ttl(item: Any) -> str | None:
    if not isinstance(item, Mapping) or "cache_control" not in item:
        return None
    control = item["cache_control"]
    if not isinstance(control, Mapping):
        raise ValueError("cache_control must be an object")
    if control.get("type") != "ephemeral":
        raise ValueError("cache_control.type must be ephemeral")
    label = control.get("ttl", "5m")
    if label not in ("5m", "1h"):
        raise ValueError("cache_control.ttl must be 5m or 1h")
    return label


def _text_blocks(blocks: Sequence[Any]) -> list[str]:
    return [
        str(block.get("text", ""))
        for block in blocks
        if isinstance(block, Mapping) and block.get("type") == "text"
    ]


def _system_messages(system: str | Sequence[Any]) -> list[dict[str, Any]]:
    if isinstance(system, str):
        return [{"role": "system", "content": system}] if system else []
    text = _text_blocks(system)
    return [{"role": "system", "content": "\n".join(text)}] if text else []


def _message_prefix(message: Any, message_index: int, block_end: int | None = None) -> list[dict[str, Any]]:
    """Use the serving adapter's text, reasoning, tool-call and result layout."""
    if not isinstance(message, Mapping):
        return []
    role = str(message.get("role", "user"))
    content = message.get("content")
    if not isinstance(content, (list, tuple)):
        return [{"role": role, "content": content if isinstance(content, str) else ""}]

    text = []
    reasoning = []
    calls = []
    results = []
    for block_index, block in enumerate(content[:block_end]):
        if not isinstance(block, Mapping):
            continue
        kind = block.get("type")
        if kind == "text":
            text.append(str(block.get("text", "")))
        elif kind == "thinking":
            reasoning.append(str(block.get("thinking", "")))
        elif kind == "tool_use":
            calls.append({
                "id": str(block.get("id") or f"call_bp_{message_index}_{block_index}"),
                "type": "function",
                "function": {
                    "name": str(block.get("name", "")),
                    "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                },
            })
        elif kind == "tool_result":
            value = block.get("content", "")
            if isinstance(value, (list, tuple)):
                value = "\n".join(_text_blocks(value))
            results.append({
                "role": "tool", "tool_call_id": str(block.get("tool_use_id", "")),
                "content": str(value),
            })

    if results and role == "user":
        if text:
            results.append({"role": "user", "content": "\n".join(text)})
        return results
    normalized: dict[str, Any] = {"role": role, "content": "\n".join(text)}
    if reasoning:
        normalized["reasoning_content"] = "\n".join(reasoning)
    if calls:
        normalized["tool_calls"] = calls
    return [normalized]


class AnthropicCacheBreakpointPlannerV3:
    """Stateless planning; each call owns its temporary prefixes and counters."""

    def extract_breakpoints(
        self, body: Mapping[str, Any], *, max_breakpoints: int = _MAX_BREAKPOINTS
    ) -> tuple[CacheBreakpointSpecV3, ...]:
        """Validate markers and snapshot their prefixes in tools/system/messages order."""
        limit = index(max_breakpoints)
        if not 0 <= limit <= _MAX_BREAKPOINTS:
            raise ValueError(f"max_breakpoints must be between 0 and {_MAX_BREAKPOINTS}")
        if not isinstance(body, Mapping):
            raise ValueError("Messages request must be an object")
        tools = _wire_items(body.get("tools"), "tools")
        messages = _wire_items(body.get("messages"), "messages")
        system = body.get("system")
        system_blocks = () if isinstance(system, str) else _wire_items(system, "system")
        system_prefix = system if isinstance(system, str) else system_blocks
        markers: list[tuple[str, int, int | None, str]] = []

        def collect(item: Any, scope: str, position: int, block_end: int | None = None) -> None:
            ttl = _marker_ttl(item)
            if ttl is not None:
                if len(markers) >= limit:
                    raise ValueError(f"at most {limit} cache_control breakpoints are allowed")
                markers.append((scope, position, block_end, ttl))

        for position, tool in enumerate(tools):
            collect(tool, "tools", position)
        for position, block in enumerate(system_blocks):
            collect(block, "system", position)
        for position, message in enumerate(messages):
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, (list, tuple)):
                    for block_end, block in enumerate(content, start=1):
                        collect(block, "messages", position, block_end)
                # A message-level marker ends after all its content blocks.
                collect(message, "messages", position)

        specs = []
        for marker_index, (scope, position, marker_block_end, ttl) in enumerate(markers):
            tool_count = position + 1 if scope == "tools" else len(tools)
            if scope == "tools":
                prefix = []
            elif scope == "system":
                prefix = _system_messages(system_blocks[:position + 1])
            else:
                prefix = _system_messages(system_prefix)
                for i, previous in enumerate(messages[:position]):
                    prefix.extend(_message_prefix(previous, i))
                prefix.extend(_message_prefix(messages[position], position, marker_block_end))
            specs.append(CacheBreakpointSpecV3(
                marker_index, scope, ttl, _TTL_SECONDS[ttl], tuple(prefix), bool(tool_count), tool_count,
            ))
        return tuple(specs)

    def resolve_token_offsets(
        self,
        breakpoints: Sequence[CacheBreakpointSpecV3],
        *,
        encode_prefix_len_fn: Callable[[Sequence[dict[str, Any]], bool], int],
        total_prompt_tokens: int,
    ) -> ResolvedBreakpointTokenPlanV3:
        """Resolve prefixes against the actual rendered prompt, not character counts.

        The encoder is called once per spec in supplied order. To encode a
        partial tool declaration, close over the specs in that same order and
        use tool_prefix_count; include_tools only indicates its presence.
        """
        total = _nonnegative(total_prompt_tokens, "total_prompt_tokens")
        by_offset: dict[int, CacheBreakpointSpecV3] = {}
        for spec in breakpoints:
            length = _nonnegative(
                encode_prefix_len_fn(spec.prefix_messages, spec.include_tools), "encoded prefix length",
            )
            offset = min(total, length)
            if not offset:
                continue
            existing = by_offset.get(offset)
            if existing is None or spec.ttl_seconds > existing.ttl_seconds:
                by_offset[offset] = spec
        points = tuple((offset, spec.ttl_seconds, spec.ttl_label) for offset, spec in sorted(by_offset.items()))
        return ResolvedBreakpointTokenPlanV3(
            points, max((ttl for _, ttl, _ in points), default=_DEFAULT_TTL_SECONDS),
        )

    def attribute_usage(
        self,
        *,
        total_prompt_tokens: int,
        matched_cached_tokens: int,
        token_plan: ResolvedBreakpointTokenPlanV3,
    ) -> AnthropicCacheUsageBreakdownV3:
        """Partition tokens into reads, writes by the ending marker, and uncached input."""
        total = _nonnegative(total_prompt_tokens, "total_prompt_tokens")
        cached = min(total, max(0, index(matched_cached_tokens)))
        cursor = cached
        writes = {"5m": 0, "1h": 0}
        for offset, _, ttl in token_plan.breakpoints:
            end = min(total, index(offset))
            if end > cursor:
                writes[ttl] += end - cursor
                cursor = end
        return AnthropicCacheUsageBreakdownV3(
            input_tokens=total - cursor,
            cache_read_input_tokens=cached,
            cache_creation_input_tokens=cursor - cached,
            ephemeral_5m_input_tokens=writes["5m"],
            ephemeral_1h_input_tokens=writes["1h"],
        )
