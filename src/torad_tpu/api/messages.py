# cython: annotation_typing=False
"""Normalize protocol message text and multimodal parts for the Inkling prompt renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from typing import Any


_ROLES = ("system", "developer", "user", "assistant", "tool")
_TEXT_PARTS = ("text", "input_text", "output_text")
_MULTIMODAL_PARTS = (
    "image_url",
    "input_image",
    "image",
    "image_bytes",
    "file",
    "input_file",
    "document",
)


class UnsupportedModalityError(ValueError):
    """An input part cannot be consumed by this text-only model."""

    def __init__(self, modality_type: str, role: str, message_index: int) -> None:
        self.modality_type = modality_type
        self.role = role
        self.message_index = message_index
        super().__init__(f"unsupported modality {modality_type!r} in message {message_index} ({role})")


@dataclass(frozen=True)
class CanonicalizedTranscriptV3:
    messages: tuple[dict[str, Any], ...]
    developer_roles_mapped: int
    content_arrays_flattened: int
    merged_system_messages: int


def _is_array(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview))


def _clone_containers(value: Any) -> Any:
    """Fast container-only clone avoiding `copy.deepcopy` memo/id overhead on large strings & bytes."""
    if isinstance(value, (str, int, float, bool, bytes)) or value is None:
        return value
    if isinstance(value, dict):
        return {k: _clone_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_containers(x) for x in value]
    if isinstance(value, tuple):
        return tuple(_clone_containers(x) for x in value)
    if isinstance(value, Mapping):
        return {k: _clone_containers(v) for k, v in value.items()}
    return deepcopy(value)


def _normalize_content(
    message: Mapping[str, Any],
    role: str,
    message_index: int,
    separator: str,
    reject: bool,
    non_text_placeholder: str | None = None,
    preserve_multimodal_parts: bool = False,
) -> tuple[str | list[dict[str, Any]] | None, bool]:
    content = message.get("content")
    if content is None:
        return (None if role == "assistant" and message.get("tool_calls") else ""), False
    if isinstance(content, str):
        return content, False
    if not _is_array(content):
        raise ValueError(f"message {message_index} content must be text, a part array, or null")

    if preserve_multimodal_parts and role in ("user", "tool"):
        has_mm = any(
            isinstance(p, Mapping) and p.get("type", "text") in _MULTIMODAL_PARTS
            for p in content
        )
        if has_mm:
            mm_parts: list[dict[str, Any]] = []
            text_acc: list[str] = []

            def _flush_texts() -> None:
                if text_acc:
                    mm_parts.append({"type": "text", "text": separator.join(text_acc)})
                    text_acc.clear()

            for part in content:
                if isinstance(part, str):
                    text_acc.append(part)
                    continue
                if not isinstance(part, Mapping):
                    raise ValueError(f"message {message_index} content parts must be objects or text")
                kind = part.get("type", "text")
                if kind == "encoded_image":
                    raise ValueError("encoded_image is an internal representation and is not accepted in requests")
                if kind in _TEXT_PARTS:
                    val = part.get("text")
                    if not isinstance(val, str):
                        raise ValueError(f"message {message_index} {kind!r} part requires a string 'text'")
                    text_acc.append(val)
                elif kind == "refusal":
                    val = part.get("refusal")
                    if not isinstance(val, str):
                        raise ValueError(f"message {message_index} 'refusal' part requires a string 'refusal'")
                    text_acc.append(val)
                elif kind in _MULTIMODAL_PARTS:
                    _flush_texts()
                    mm_parts.append(_clone_containers(dict(part)))
                else:
                    if reject:
                        raise UnsupportedModalityError(str(kind), role, message_index)
                    if non_text_placeholder is not None:
                        text_acc.append(non_text_placeholder.format(kind=str(kind)))
            _flush_texts()
            return mm_parts, False

    pieces = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
            continue
        if not isinstance(part, Mapping):
            raise ValueError(f"message {message_index} content parts must be objects or text")
        kind = part.get("type", "text")
        if kind == "encoded_image":
            raise ValueError("encoded_image is an internal representation and is not accepted in requests")
        if kind in _TEXT_PARTS:
            key = "text"
        elif kind == "refusal":
            key = "refusal"
        else:
            if reject:
                raise UnsupportedModalityError(str(kind), role, message_index)
            if non_text_placeholder is not None:
                pieces.append(non_text_placeholder.format(kind=str(kind)))
            continue
        value = part.get(key)
        if not isinstance(value, str):
            raise ValueError(f"message {message_index} {kind!r} part requires a string {key!r}")
        pieces.append(value)
    return separator.join(pieces), True


def _merge_system_preamble(messages: list[dict[str, Any]]) -> tuple[tuple[dict[str, Any], ...], int]:
    count = 0
    while (
        count < len(messages)
        and messages[count]["role"] == "system"
        and isinstance(messages[count].get("content"), str)
    ):
        count += 1
    if count < 2:
        return tuple(messages), 0

    leading = []
    metadata = {}
    texts: list[str] = []
    for message in messages[:count]:
        fields = {key: value for key, value in message.items() if key not in ("role", "content")}
        if texts and fields != metadata:
            leading.append({"role": "system", "content": "\n\n".join(texts), **metadata})
            texts = []
        metadata = fields
        texts.append(message["content"])
    leading.append({"role": "system", "content": "\n\n".join(texts), **metadata})
    return tuple(leading + messages[count:]), count - len(leading)


class ProtocolMessageCanonicalizerV3:
    """Canonicalize OpenAI-style messages; retain only aggregate statistics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._totals = dict.fromkeys((
            "transcripts_canonicalized", "rejected_transcripts", "unsupported_modality_rejections",
            "developer_roles_mapped", "content_arrays_flattened", "merged_system_messages",
        ), 0)

    def canonicalize_openai_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        merge_consecutive_system: bool = True,
        reject_non_text_modalities: bool = True,
        non_text_placeholder: str | None = None,
        part_separator: str = "\n",
        preserve_multimodal_parts: bool = False,
    ) -> CanonicalizedTranscriptV3:
        """Keep whitespace, flatten text parts (unless preserving multimodal), and merge compatible leading systems."""
        developers = flattened = 0
        normalized = []
        try:
            if not _is_array(messages):
                raise ValueError("messages must be an array")
            if not isinstance(part_separator, str):
                raise ValueError("part_separator must be a string")
            for i, message in enumerate(messages):
                if not isinstance(message, Mapping):
                    raise ValueError(f"message {i} must be an object")
                role = message.get("role")
                if role not in _ROLES:
                    raise ValueError(f"message {i} has an unsupported role")
                content, was_array = _normalize_content(
                    message,
                    role,
                    i,
                    part_separator,
                    reject_non_text_modalities,
                    non_text_placeholder=non_text_placeholder,
                    preserve_multimodal_parts=preserve_multimodal_parts,
                )
                if len(message) <= 2 and "role" in message and ("content" in message or len(message) == 1):
                    extras = {}
                else:
                    extras = {
                        key: _clone_containers(value)
                        for key, value in message.items()
                        if key not in ("role", "content")
                    }
                canonical_role = "system" if role == "developer" else role
                normalized.append({"role": canonical_role, "content": content, **extras})
                developers += role == "developer"
                flattened += was_array
        except ValueError as exc:
            with self._lock:
                self._totals["rejected_transcripts"] += 1
                self._totals["unsupported_modality_rejections"] += isinstance(exc, UnsupportedModalityError)
            raise

        messages_out, merged = _merge_system_preamble(normalized) if merge_consecutive_system else (tuple(normalized), 0)
        with self._lock:
            self._totals["transcripts_canonicalized"] += 1
            self._totals["developer_roles_mapped"] += developers
            self._totals["content_arrays_flattened"] += flattened
            self._totals["merged_system_messages"] += merged
        return CanonicalizedTranscriptV3(messages_out, developers, flattened, merged)

    def stats(self) -> dict[str, Any]:
        """Snapshot successful transformation counts and rejected transcripts."""
        with self._lock:
            return self._totals.copy()
