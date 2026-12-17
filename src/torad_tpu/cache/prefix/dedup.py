"""Elide repeated tool text within a request without changing its first occurrence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from threading import Lock
from typing import Any, cast

from torad_tpu.config.context import is_compaction_request


@dataclass(frozen=True)
class DedupedBlockRecord:
    message_index: int
    first_seen_index: int
    first_tool_call_id: str | None
    content_sha256: str
    char_len: int
    line_count: int
    chars_saved: int


@dataclass(frozen=True)
class DeduplicationResult:
    messages: list[dict[str, Any]]
    deduped: bool
    elided_blocks: tuple[DedupedBlockRecord, ...]
    chars_saved: int
    estimated_tokens_saved: int


@dataclass(frozen=True)
class CacheBreakpointHint:
    message_index: int
    role: str
    cache_type: str
    estimated_prefix_tokens: int
    aligned_page_boundary_tokens: int


def extract_cache_control_breakpoints(
    messages: Sequence[Mapping[str, Any]],
    *,
    page_size: int = 1024,
    chars_per_token: float = 3.8,
) -> list[CacheBreakpointHint]:
    """Estimate each marked prefix through the end of its block using text only.

    These hints exclude tokenizer/template overhead and are not exact cache keys.
    """
    if page_size <= 0 or not isfinite(chars_per_token) or chars_per_token <= 0:
        raise ValueError("page_size and chars_per_token must be positive and finite")

    hints: list[CacheBreakpointHint] = []
    prefix_chars = 0

    def visit(part: Any, message_index: int, role: str) -> None:
        nonlocal prefix_chars
        if isinstance(part, str):
            prefix_chars += len(part)
        elif isinstance(part, list):
            for child in part:
                visit(child, message_index, role)
        elif isinstance(part, Mapping):
            visit(part.get("content", part.get("text")), message_index, role)
            marker = part.get("cache_control")
            if (
                role in ("system", "user", "tool")
                and isinstance(marker, Mapping)
                and marker.get("type") == "ephemeral"
            ):
                tokens = int(prefix_chars / chars_per_token)
                hints.append(CacheBreakpointHint(
                    message_index, role, "ephemeral", tokens, tokens // page_size * page_size,
                ))

    for index, message in enumerate(messages):
        visit(message, index, str(message.get("role", "")))
    return hints


def _text_part(part: Any) -> str | None:
    if isinstance(part, str):
        return part
    if isinstance(part, Mapping) and part.get("type", "text") in ("text", "input_text"):
        text = part.get("text")
        if isinstance(text, str):
            return text
    return None


def _tool_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        return None
    if len(content) == 1:
        return _text_part(content[0])
    # Match the normalized wire text without discarding media or per-part annotations.
    parts: list[str] = []
    for part in content:
        text = _text_part(part)
        if text is None or (isinstance(part, Mapping) and part.keys() - {"type", "text"}):
            return None
        parts.append(text)
    return "\n".join(parts)


def _tool_call_id(block: Mapping[str, Any]) -> str | None:
    call_id = block.get("tool_call_id") or block.get("tool_use_id")
    return call_id if isinstance(call_id, str) and call_id else None


def _compaction_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt non-dict mappings for the guard without changing returned messages."""
    view = messages
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in ("system", "developer") and not (role == "user" and index == len(messages) - 1):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, Mapping) and not isinstance(part, dict) for part in content
        ):
            message = {
                **message,
                "content": [dict(part) if isinstance(part, Mapping) else part for part in content],
            }
        elif not isinstance(message, dict):
            message = dict(message)
        if message is not messages[index]:
            if view is messages:
                view = messages.copy()
            view[index] = message
    return view


class IntraSessionBlockDeduplicatorV3:
    """Keep per-request deduplication state and share only the counters across calls."""

    def __init__(
        self,
        *,
        min_chars: int = 2048,
        preserve_recent_messages: int = 2,
        chars_per_token: float = 3.8,
        enabled: bool = True,
    ):
        if min_chars < 0 or preserve_recent_messages < 0:
            raise ValueError("min_chars and preserve_recent_messages must be non-negative")
        if not isfinite(chars_per_token) or chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive and finite")

        self._min_chars = min_chars
        self._preserve_recent_messages = preserve_recent_messages
        self._chars_per_token = chars_per_token
        self._enabled = enabled
        self._lock = Lock()
        self._stats = dict.fromkeys((
            "requests_scanned",
            "requests_deduped",
            "blocks_elided",
            "chars_saved",
            "estimated_tokens_saved",
            "compaction_requests_skipped",
        ), 0)

    def deduplicate_messages(self, messages: Sequence[Mapping[str, Any]]) -> DeduplicationResult:
        """Replace older duplicate text, copying only changed containers."""
        # The public result type reflects JSON dicts, but preserve untouched Mapping
        # instances by identity as well.
        output = cast("list[dict[str, Any]]", list(messages))
        if not self._enabled:
            return DeduplicationResult(output, False, (), 0, 0)

        compaction = is_compaction_request(_compaction_view(output))
        records: list[DedupedBlockRecord] = []
        if not compaction:
            self._elide_duplicates(output, records)

        chars_saved = sum(record.chars_saved for record in records)
        result = DeduplicationResult(
            output, bool(records), tuple(records), chars_saved, int(chars_saved / self._chars_per_token),
        )
        with self._lock:
            self._stats["requests_scanned"] += 1
            self._stats["requests_deduped"] += int(result.deduped)
            self._stats["blocks_elided"] += len(records)
            self._stats["chars_saved"] += result.chars_saved
            self._stats["estimated_tokens_saved"] += result.estimated_tokens_saved
            self._stats["compaction_requests_skipped"] += int(compaction)
        return result

    def _elide_duplicates(
        self,
        messages: list[dict[str, Any]],
        records: list[DedupedBlockRecord],
    ) -> None:
        seen: dict[str, tuple[int, str | None, str]] = {}

        def reference(text: str, call_id: str | None, index: int) -> str | None:
            if len(text) < self._min_chars:
                return None

            digest = sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
            first = seen.get(digest)
            if first is None:
                seen[digest] = (index, call_id, text)
                return None
            first_index, first_id, original = first
            if text != original:
                return None

            char_len = len(text)
            line_count = len(text.splitlines())
            tool_id = f", tool call {first_id!r}" if first_id is not None else ""
            stub = (
                f"[Tool Result duplicate: see message {first_index}{tool_id}; "
                f"sha256={digest[:12]}, {line_count} lines, {char_len} chars]"
            )
            saved = char_len - len(stub)
            if saved <= 0:
                return None
            records.append(DedupedBlockRecord(
                index, first_index, first_id, digest, char_len, line_count, saved,
            ))
            return stub

        def rewrite_payload(content: Any, call_id: str | None, index: int) -> Any:
            text = _tool_text(content)
            stub = reference(text, call_id, index) if text is not None else None
            if stub is None:
                return content
            if isinstance(content, str):
                return stub
            part = content[0]
            return [{**part, "text": stub} if isinstance(part, Mapping) else stub]

        def rewrite_user_part(part: Any, call_id: str | None, index: int) -> Any:
            if isinstance(part, Mapping) and part.get("type") == "tool_result":
                key = "content" if "content" in part else "text"
                payload = part.get(key)
                updated = rewrite_payload(payload, _tool_call_id(part) or call_id, index)
                return {**part, key: updated} if updated is not payload else part
            text = _text_part(part)
            if text is not None and text.startswith("[Tool Result "):
                part_id = _tool_call_id(part) if isinstance(part, Mapping) else None
                stub = reference(text, part_id or call_id, index)
                if stub is not None:
                    return {**part, "text": stub} if isinstance(part, Mapping) else stub
            return part

        for index in range(len(messages) - self._preserve_recent_messages):
            message = messages[index]
            role = message.get("role")
            if role not in ("user", "tool"):
                continue
            content = message.get("content")
            call_id = _tool_call_id(message)
            updated = content
            if role == "tool":
                updated = rewrite_payload(content, call_id, index)
            elif isinstance(content, list):
                for part_index, part in enumerate(content):
                    replacement = rewrite_user_part(part, call_id, index)
                    if replacement is not part:
                        if updated is content:
                            updated = content.copy()
                        updated[part_index] = replacement
            else:
                updated = rewrite_user_part(content, call_id, index)
            if updated is not content:
                messages[index] = {**message, "content": updated}

    def stats(self) -> dict[str, int]:
        """Return a consistent snapshot of enabled requests, including skipped compactions."""
        with self._lock:
            return self._stats.copy()
