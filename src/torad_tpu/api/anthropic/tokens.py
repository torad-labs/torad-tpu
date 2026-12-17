"""Exact local Anthropic-style token counts without storing prompt content.

Normalization follows the Inkling Anthropic text/multimodal/tool rendering path.
Malformed content blocks are rejected before reaching the encoder.
"""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import blake2b, sha256
import json
import math
from operator import index
from secrets import token_bytes
from threading import Lock
import time
from typing import Any

from torad_tpu.models.inkling2_small.chat import fetch_safe_remote_media_bytes
from torad_tpu.config.context import DEFAULT_ADVERTISED_CONTEXT, DEFAULT_PHYSICAL_MAX_CONTEXT


_Messages = list[dict[str, Any]]
_Tools = list[dict[str, Any]] | None
_Encode = Callable[[_Messages, _Tools, str | None], int]
_CANONICAL_JSON = json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
_ALLOWED_IMAGE_MEDIA = frozenset(("image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"))


@dataclass(frozen=True)
class CountTokensResultV3:
    input_tokens: int
    cache_hit: bool
    remaining_context_tokens: int
    exceeds_context: bool
    recommend_compaction: bool

    def to_anthropic_response(self) -> dict[str, Any]:
        return {"input_tokens": self.input_tokens}

    def to_extended_headers(self) -> dict[str, str]:
        return {
            "X-Torad-Remaining-Context-Tokens": str(self.remaining_context_tokens),
            "X-Torad-Recommend-Compaction": "true" if self.recommend_compaction else "false",
            "X-Torad-Count-Cache": "HIT" if self.cache_hit else "MISS",
        }


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _text_blocks(blocks: list[Any], field: str) -> str:
    parts = []
    for block in blocks:
        if (not isinstance(block, Mapping) or block.get("type") != "text"
                or not isinstance(block.get("text"), str)):
            raise ValueError(f"{field} must contain only text blocks")
        parts.append(block["text"])
    return "\n".join(parts)


def collapse_multimodal_parts(parts: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Collapse pure-text or adjacent text blocks identically across count_tokens and generation."""
    if not parts:
        return ""
    has_non_text = any(p.get("type") != "text" for p in parts)
    if not has_non_text:
        return "\n".join(str(p.get("text", "")) for p in parts)
    merged: list[dict[str, Any]] = []
    txt_buf: list[str] = []
    for p in parts:
        if p.get("type") == "text":
            txt_buf.append(str(p.get("text", "")))
        else:
            if txt_buf:
                merged.append({"type": "text", "text": "\n".join(txt_buf)})
                txt_buf.clear()
            merged.append(p)
    if txt_buf:
        merged.append({"type": "text", "text": "\n".join(txt_buf)})
    return merged


def _normalize_anthropic_image_block(
    block: Mapping[str, Any],
    field: str,
    *,
    vision_enabled: bool = True,
    non_text_placeholder: str = "[{kind} omitted: TPU vision encoder not loaded yet]",
) -> list[dict[str, Any]]:
    kind = str(block.get("type") or "image")
    if kind == "image_bytes":
        raw = block.get("bytes")
        if not isinstance(raw, (bytes, bytearray)) or len(raw) < 8:
            raise ValueError(f"{field} image_bytes must contain valid image bytes")
        if not vision_enabled:
            return []
        raw_b = bytes(raw)
        media = str(block.get("media_type") or "image/png")
        sha = block.get("sha256")
        if not isinstance(sha, str) or len(sha) < 16:
            sha = sha256(raw_b).hexdigest()
        return [{"type": "image_bytes", "bytes": raw_b, "media_type": media, "sha256": sha}]

    source = block.get("source")
    if not isinstance(source, Mapping):
        raise ValueError(f"{field} image.source must be an object")
    stype = source.get("type")
    if stype == "base64":
        raw_media = source.get("media_type")
        if not isinstance(raw_media, str) or raw_media.lower() not in _ALLOWED_IMAGE_MEDIA:
            raise ValueError(f"{field} image.source.media_type must be a supported image/* MIME type")
        media = raw_media
        b64_data = source.get("data")
        if not isinstance(b64_data, str) or not b64_data.strip():
            raise ValueError(f"{field} image.source.data must be a non-empty base64 string")
        from torad_tpu.cache.transcript.continuity import decode_strict_base64

        try:
            raw_b = decode_strict_base64(b64_data)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"{field} invalid base64 image data: {exc}") from exc
        if len(raw_b) < 8:
            raise ValueError(f"{field} decoded image data is too short")
        if not vision_enabled:
            return [{"type": "text", "text": non_text_placeholder.format(kind=kind)}]
        return [
            {
                "type": "image_bytes",
                "bytes": raw_b,
                "media_type": media.lower(),
                "sha256": sha256(raw_b).hexdigest(),
            }
        ]
    if stype == "url":
        url = source.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"{field} image.source.url must be a non-empty string")
        u_str = url.strip()
        u_low = u_str.lower()
        if u_low.startswith("data:"):
            comma = u_str.find(",")
            if comma < 0 or ";base64" not in u_str[:comma].lower():
                raise ValueError(f"{field} data URI image must be base64-encoded")
            meta = u_str[5:comma].split(";", 1)[0].strip().lower()
            if meta and meta not in _ALLOWED_IMAGE_MEDIA:
                raise ValueError(f"{field} unsupported image data URI media_type: {meta!r}")
            try:
                raw_b = base64.b64decode(u_str[comma + 1 :], validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"{field} invalid base64 data URI: {exc}") from exc
            if len(raw_b) < 8:
                raise ValueError(f"{field} decoded image data URI is too short")
            if not vision_enabled:
                return [{"type": "text", "text": non_text_placeholder.format(kind=kind)}]
            return [
                {
                    "type": "image_bytes",
                    "bytes": raw_b,
                    "media_type": meta or "image/png",
                    "sha256": sha256(raw_b).hexdigest(),
                }
            ]
        if u_low.startswith(("http://", "https://")):
            if not vision_enabled:
                return [{"type": "text", "text": non_text_placeholder.format(kind=kind)}]
            mtype, raw_b = fetch_safe_remote_media_bytes(u_str)
            if len(raw_b) < 8:
                raise ValueError(f"{field} remote image data is too short")
            return [
                {
                    "type": "image_bytes",
                    "bytes": raw_b,
                    "media_type": mtype,
                    "sha256": sha256(raw_b).hexdigest(),
                }
            ]
    raise ValueError(f"{field} unsupported or malformed image source")


def _tool_result_content(
    blocks: list[Any], field: str, *, vision_enabled: bool = True
) -> str | list[dict[str, Any]]:
    has_media = any(
        isinstance(b, Mapping) and b.get("type") in ("image", "image_bytes")
        for b in blocks
    )
    if not has_media:
        return _text_blocks(blocks, field)
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise ValueError(f"{field} blocks must be objects")
        btype = block.get("type")
        if btype == "text" and isinstance(block.get("text"), str):
            parts.append({"type": "text", "text": block["text"]})
        elif btype in ("image", "image_bytes"):
            parts.extend(
                _normalize_anthropic_image_block(block, field, vision_enabled=vision_enabled)
            )
        else:
            raise ValueError(f"{field} contains unsupported block type {btype!r}")
    return collapse_multimodal_parts(parts)


def _tool_arguments(value: Any) -> str:
    if not isinstance(value, Mapping):
        raise ValueError("tool_use.input must be an object")
    try:
        return json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("tool_use.input must contain valid JSON") from None


def _append_message(out: _Messages, message: Any, *, vision_enabled: bool = True) -> None:
    if not isinstance(message, Mapping) or message.get("role") not in ("user", "assistant"):
        raise ValueError("messages must contain user or assistant objects")
    role = message["role"]
    content = message.get("content")
    if isinstance(content, str):
        out.append({"role": role, "content": content})
        return
    if not isinstance(content, list):
        raise ValueError("message content must be text or a list of content blocks")

    user_parts: list[dict[str, Any]] = []
    reasons, calls, results = [], [], []
    for block in content:
        if not isinstance(block, Mapping):
            raise ValueError("message content blocks must be objects")
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            user_parts.append({"type": "text", "text": block["text"]})
        elif role == "user" and kind in ("image", "image_bytes"):
            user_parts.extend(
                _normalize_anthropic_image_block(
                    block, "message.content", vision_enabled=vision_enabled
                )
            )
        elif role == "assistant" and kind == "thinking" and isinstance(block.get("thinking"), str):
            reasons.append(block["thinking"])
        elif role == "assistant" and kind == "redacted_thinking" and isinstance(block.get("data"), str):
            continue
        elif role == "assistant" and kind == "tool_use":
            calls.append({
                "id": _required_text(block.get("id"), "tool_use.id"),
                "type": "function",
                "function": {
                    "name": _required_text(block.get("name"), "tool_use.name"),
                    "arguments": _tool_arguments(block.get("input")),
                },
            })
        elif role == "user" and kind == "tool_result":
            call_id = _required_text(block.get("tool_use_id"), "tool_result.tool_use_id")
            result = block.get("content", "")
            if isinstance(result, list):
                result = _tool_result_content(
                    result, "tool_result.content", vision_enabled=vision_enabled
                )
            elif not isinstance(result, str):
                raise ValueError("tool_result.content must be text or a list of content blocks")
            results.append({"role": "tool", "tool_call_id": call_id, "content": result})
        else:
            raise ValueError("unsupported or malformed message content block")

    if results:
        out.extend(results)
        if not user_parts:
            return
    normalized_content: Any = collapse_multimodal_parts(user_parts)
    normalized: dict[str, Any] = {"role": role, "content": normalized_content}
    if reasons:
        normalized["reasoning_content"] = "\n".join(reasons)
    if calls:
        normalized["tool_calls"] = calls
    out.append(normalized)


def _normalize_tools(value: Any) -> _Tools:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("tools must be a list")
    normalized = []
    for tool in value:
        if not isinstance(tool, Mapping):
            raise ValueError("tools must contain objects")
        if tool.get("type") == "function":
            function = tool.get("function")
            if not isinstance(function, Mapping):
                raise ValueError("tools[].function must be an object")
            schema = function.get("parameters")
        elif tool.get("type") in (None, "custom"):
            function = tool
            schema = function.get("input_schema")
        else:
            raise ValueError("unsupported tool type")
        name = _required_text(function.get("name"), "tool name")
        description = function.get("description", "")
        if not isinstance(description, str):
            raise ValueError("tool description must be text")
        if schema is not None and not isinstance(schema, Mapping):
            raise ValueError("tool input schema must be an object")
        parameters = dict(schema) if schema else {"type": "object", "properties": {}}
        normalized.append({
            "type": "function", "function": {"name": name, "description": description, "parameters": parameters},
        })
    return normalized or None


def _effort(value: Any) -> str | float:
    from torad_tpu.models.inkling2_small.chat import coerce_effort_value

    res = coerce_effort_value(value, strict_named=True)
    if res is None:
        raise ValueError("unsupported reasoning effort")
    return res


def _extract_output_config_effort(container: Any) -> str | float | None:
    if not isinstance(container, Mapping):
        return None
    oc = container.get("output_config")
    if oc is None:
        return None
    if not isinstance(oc, Mapping):
        raise ValueError("output_config must be an object")
    if oc.get("effort") is None:
        return None
    return _effort(oc["effort"])


def _normalize_effort(body: Mapping[str, Any]) -> str | float | None:
    from torad_tpu.models.inkling2_small.chat import extract_current_turn_output_config_effort

    raw_msgs = body.get("messages")
    msg_effort = extract_current_turn_output_config_effort(raw_msgs, strict_named=True)
    top_oc_effort = _extract_output_config_effort(body)
    req_effort = _effort(body["reasoning_effort"]) if body.get("reasoning_effort") is not None else None

    thinking = body.get("thinking")
    effort: str | float | None = None
    if thinking is not None:
        if not isinstance(thinking, Mapping):
            raise ValueError("thinking must be an object")
        kind = thinking.get("type")
        if isinstance(kind, str):
            kind = kind.lower()
        if kind not in (None, "enabled", "adaptive", "disabled"):
            raise ValueError("unsupported thinking type")
        explicit = _effort(thinking["effort"]) if "effort" in thinking else None
        budget = thinking.get("budget_tokens")
        if "budget_tokens" in thinking and (type(budget) is not int or budget <= 0):
            raise ValueError("thinking.budget_tokens must be a positive integer")
        has_alt_effort = (
            explicit is not None
            or msg_effort is not None
            or req_effort is not None
            or top_oc_effort is not None
        )
        if kind == "enabled" and budget is None and not has_alt_effort:
            raise ValueError("thinking.budget_tokens is required when thinking is enabled")
        if kind is None and explicit is None:
            raise ValueError("thinking requires a type or effort")
        if kind == "disabled":
            effort = "none"
        elif explicit is not None:
            effort = explicit
        elif budget is None:
            effort = "high"
        elif budget <= 2048:
            effort = "low"
        elif budget <= 8192:
            effort = "medium"
        elif budget <= 24_576:
            effort = "high"
        else:
            effort = "max"
    if msg_effort is not None:
        return msg_effort
    if req_effort is not None:
        return req_effort
    if top_oc_effort is not None and effort != "none":
        return top_oc_effort
    return effort


def normalize_count_tokens_body(
    body: Mapping[str, Any], *, vision_enabled: bool = True
) -> tuple[_Messages, _Tools, str | None]:
    """Validate prompt-bearing fields and convert them to Inkling renderer input."""
    if not isinstance(body, Mapping):
        raise ValueError("count_tokens body must be an object")
    if body.get("model") is not None:
        _required_text(body["model"], "model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    out: _Messages = []
    system = body.get("system")
    if isinstance(system, list):
        if system:
            out.append({"role": "system", "content": _text_blocks(system, "system")})
    elif isinstance(system, str):
        if system:
            out.append({"role": "system", "content": system})
    elif system is not None:
        raise ValueError("system must be text or a list of text blocks")

    for message in messages:
        _append_message(out, message, vision_enabled=vision_enabled)
    eff_val = _normalize_effort(body)
    return out, _normalize_tools(body.get("tools")), (str(eff_val) if eff_val is not None else None)


def _nonnegative_integer(value: Any, field: str) -> int:
    try:
        integer = index(value)
    except TypeError:
        raise ValueError(f"{field} must be a nonnegative integer") from None
    if isinstance(value, bool) or integer < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return integer


def _json_safe_messages_for_digest(messages: _Messages) -> list[dict[str, Any]]:
    has_bytes = any(isinstance(m.get("content"), list) for m in messages)
    if not has_bytes:
        return messages
    safe_msgs: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            safe_msgs.append(m)
            continue
        safe_parts = []
        for p in c:
            if isinstance(p, dict) and p.get("type") == "image_bytes":
                safe_parts.append(
                    {
                        "type": "image_bytes",
                        "media_type": p.get("media_type", "image/png"),
                        "sha256": p.get("sha256") or sha256(p["bytes"]).hexdigest(),
                    }
                )
            else:
                safe_parts.append(p)
        safe_msgs.append({**m, "content": safe_parts})
    return safe_msgs


class AnthropicCountTokensPlannerV3:
    """Bound reuse to one renderer/tokenizer lifetime; never keep raw prompts."""

    normalize_count_tokens_body = staticmethod(normalize_count_tokens_body)

    def __init__(
        self, *, max_entries: int = 1024, ttl_seconds: float = 600.0, clock: Callable[[], float] = time.monotonic,
    ):
        self._max_entries = _nonnegative_integer(max_entries, "max_entries")
        if not math.isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("ttl_seconds must be finite and nonnegative")
        self._ttl = ttl_seconds
        self._clock = clock
        self._digest_key = token_bytes(32)
        self._cache: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._lock = Lock()
        self._hits = self._misses = self._evictions = self._expired = 0

    def _digest(
        self,
        model: str | None,
        messages: _Messages,
        tools: _Tools,
        effort: str | None,
        *,
        vision_enabled: bool = True,
    ) -> bytes:
        digest = blake2b(digest_size=32, key=self._digest_key)
        safe_msgs = _json_safe_messages_for_digest(messages)
        try:
            for chunk in _CANONICAL_JSON.iterencode((model, bool(vision_enabled), safe_msgs, tools, effort)):
                digest.update(chunk.encode("utf-8"))
        except (TypeError, ValueError, RecursionError):
            raise ValueError("prompt fields must be valid UTF-8 JSON") from None
        return digest.digest()

    def _purge_expired(self, now: float) -> None:
        stale = [key for key, (_, expires_at) in self._cache.items() if expires_at <= now]
        for key in stale:
            del self._cache[key]
        self._expired += len(stale)

    def _exact_count(self, digest: bytes, messages: _Messages, tools: _Tools, effort: str | None,
                     encode_fn: _Encode) -> tuple[int, bool]:
        with self._lock:
            entry = self._cache.get(digest)
            if entry is not None:
                if entry[1] > self._clock():
                    self._cache.move_to_end(digest)
                    self._hits += 1
                    return entry[0], True
                del self._cache[digest]
                self._expired += 1
            self._misses += 1

        count = _nonnegative_integer(encode_fn(messages, tools, effort), "encoder token count")
        if self._max_entries and self._ttl:
            with self._lock:
                now = self._clock()
                current = self._cache.get(digest)
                if current is not None:
                    if current[1] > now:
                        self._cache.move_to_end(digest)
                        return count, False
                    del self._cache[digest]
                    self._expired += 1
                if len(self._cache) >= self._max_entries:
                    self._purge_expired(now)
                    if len(self._cache) >= self._max_entries:
                        self._cache.popitem(last=False)
                        self._evictions += 1
                self._cache[digest] = count, now + self._ttl
        return count, False

    def count_tokens(
        self,
        body: Mapping[str, Any],
        *,
        encode_fn: _Encode,
        max_context: int = DEFAULT_PHYSICAL_MAX_CONTEXT,
        advertised_context: int = DEFAULT_ADVERTISED_CONTEXT,
        compaction_warn_ratio: float = 0.85,
        vision_enabled: bool = True,
    ) -> CountTokensResultV3:
        maximum = _nonnegative_integer(max_context, "max_context")
        advertised = _nonnegative_integer(advertised_context, "advertised_context")
        if not maximum or not advertised:
            raise ValueError("context limits must be positive")
        if not 0 <= compaction_warn_ratio <= 1:
            raise ValueError("compaction_warn_ratio must be in [0, 1]")

        messages, tools, effort = self.normalize_count_tokens_body(
            body, vision_enabled=vision_enabled
        )
        key = self._digest(
            body.get("model"), messages, tools, effort, vision_enabled=vision_enabled
        )
        count, cache_hit = self._exact_count(key, messages, tools, effort, encode_fn)
        return CountTokensResultV3(
            count, cache_hit, max(0, advertised - count), count >= maximum,
            count >= int(advertised * compaction_warn_ratio),
        )

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._purge_expired(self._clock())
            return {
                "cached_entries": len(self._cache), "hits": self._hits, "misses": self._misses,
                "evictions": self._evictions, "expired": self._expired,
            }
