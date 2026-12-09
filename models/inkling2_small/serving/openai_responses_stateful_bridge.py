# cython: annotation_typing=False
"""Translate stateful Responses turns to chat messages and back."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import isfinite
from operator import index
from threading import Lock
from typing import Any
from uuid import uuid4

_TEXT_PART_KINDS = ("input_text", "output_text", "text")
_MULTIMODAL_PART_KINDS = (
    "input_image",
    "image_url",
    "image",
    "image_bytes",
    "input_file",
    "file",
    "document",
)


def _clone_containers(value: Any) -> Any:
    """Fast container-only clone avoiding `copy.deepcopy` memo overhead on large transcripts."""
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


@dataclass(frozen=True)
class ResolvedResponsesTurnV3:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    reasoning_effort: str | None
    response_format: dict[str, Any] | None
    max_tokens: int
    temperature: float | None
    top_p: float | None
    store: bool
    previous_response_id: str | None
    prior_token_ids: tuple[int, ...] | None
    # Distinguish a synthesized leading instruction from system input history.
    _has_instructions: bool = field(default=False, repr=False, compare=False)
    _tenant_id: str | None = field(default=None, repr=False, compare=False)

    @property
    def _owner_id(self) -> str | None:
        return self._tenant_id


@dataclass(frozen=True)
class StoredResponseRecord:
    response_id: str
    created_at: float
    model: str
    full_messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...] | None
    committed_token_ids: tuple[int, ...] | None
    response_object: dict[str, Any] = field(default_factory=dict)
    owner_id: str | None = None

    @property
    def tenant_id(self) -> str | None:
        return self.owner_id


@dataclass(frozen=True)
class _StoredTurn:
    record: StoredResponseRecord
    expires_at: float
    reasoning_effort: str | None
    has_instructions: bool
    tenant_id: str | None = None


def _json_text(value: Any, *, sort_keys: bool = False) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("expected a string or JSON value") from exc


def _call_to_chat(call: Any) -> dict[str, Any]:
    if not isinstance(call, Mapping):
        raise ValueError("function call must be an object")
    function = call.get("function", call)
    if not isinstance(function, Mapping):
        raise ValueError("function call arguments must be associated with a function object")
    call_id = call.get("call_id", call.get("id"))
    name = function.get("name")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        raise ValueError("function call requires a call ID and name")
    args = function.get("arguments", function.get("input", {}))
    return {
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": _json_text(args)},
    }


def _message_content(content: Any, *, allow_multimodal: bool = False) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("message content must be text or a list of content parts")
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        elif isinstance(part, Mapping) and part.get("type") in _TEXT_PART_KINDS:
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("message content part requires text")
            parts.append({"type": "text", "text": text})
        elif allow_multimodal and isinstance(part, Mapping) and part.get("type") in _MULTIMODAL_PART_KINDS:
            parts.append(_clone_containers(dict(part)))
        else:
            raise ValueError("unsupported message content part")
    return parts


def _input_message(item: Mapping[str, Any]) -> dict[str, Any]:
    role = item.get("role")
    if role not in ("system", "developer", "user", "assistant", "tool"):
        raise ValueError("invalid input message role")
    message: dict[str, Any] = {"role": role}
    content = item.get("content")
    if role == "assistant":
        calls = item.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise ValueError("assistant tool_calls must be a list")
            message["tool_calls"] = [_call_to_chat(call) for call in calls]
        reasoning = item.get("reasoning_content")
        if reasoning is not None:
            if not isinstance(reasoning, str):
                raise ValueError("reasoning_content must be text")
            message["reasoning_content"] = reasoning
    if role == "tool":
        call_id = item.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("tool message requires tool_call_id")
        message["tool_call_id"] = call_id
    if role in ("assistant", "tool") and isinstance(item.get("name"), str):
        message["name"] = item["name"]
    message["content"] = (
        None if content is None and (message.get("tool_calls") or message.get("reasoning_content"))
        else _message_content(content, allow_multimodal=(role in ("user", "tool")))
    )
    return message


def _is_multimodal_tool_output_list(output: Any) -> bool:
    if not isinstance(output, list) or not output:
        return False
    has_media = False
    for elem in output:
        if not isinstance(elem, Mapping):
            return False
        etype = elem.get("type")
        if etype in _MULTIMODAL_PART_KINDS:
            has_media = True
        elif etype in _TEXT_PART_KINDS:
            if not isinstance(elem.get("text"), str):
                return False
        else:
            return False
    return has_media


def _input_messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if not isinstance(value, list):
        raise ValueError("input must be text or a list of items")
    messages: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("input items must be objects")
        kind = item.get("type")
        if kind == "message" or (kind is None and "role" in item):
            messages.append(_input_message(item))
        elif kind == "input_text":
            text = item.get("text")
            if not isinstance(text, str):
                raise ValueError("input_text requires text")
            messages.append({"role": "user", "content": text})
        elif kind in _MULTIMODAL_PART_KINDS:
            messages.append({"role": "user", "content": [_clone_containers(dict(item))]})
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id or "output" not in item:
                raise ValueError("function_call_output requires call_id and output")
            raw_out = item["output"]
            if _is_multimodal_tool_output_list(raw_out):
                tool_content: Any = _message_content(raw_out, allow_multimodal=True)
            else:
                tool_content = _json_text(raw_out)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})
        else:
            raise ValueError(f"unsupported input item type: {kind!r}")
    return messages


def _chat_tools(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("tools must be a list")
    tools = []
    for tool in value:
        if not isinstance(tool, Mapping) or tool.get("type", "function") != "function":
            raise ValueError("only function tools are supported")
        function = tool.get("function", tool)
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("function tool requires a name")
        tools.append({
            "type": "function",
            "function": _clone_containers({k: function[k] for k in ("name", "description", "parameters", "strict") if k in function}),
        })
    return tools


def _response_format(text: Any) -> dict[str, Any] | None:
    if text is None:
        return None
    if not isinstance(text, Mapping):
        raise ValueError("text must be an object")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, Mapping):
        raise ValueError("text.format must be an object")
    kind = fmt.get("type")
    if kind in ("text", "json_object"):
        return {"type": kind}
    if kind == "json_schema":
        schema = fmt.get("json_schema", fmt)
        if not isinstance(schema, Mapping) or not isinstance(schema.get("schema"), Mapping):
            raise ValueError("text.format json_schema requires a schema object")
        return {
            "type": kind,
            "json_schema": _clone_containers({k: schema[k] for k in ("name", "schema", "strict") if k in schema}),
        }
    raise ValueError(f"unsupported text.format type: {kind!r}")


def _optional_number(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    error = f"{field_name} must be a finite nonnegative number"
    if type(value) not in (int, float):
        raise ValueError(error)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not isfinite(number) or number < 0:
        raise ValueError(error)
    return number


def _response_status(finish_reason: str) -> tuple[str, str | None]:
    reason = {"length": "max_output_tokens", "content_filter": "content_filter"}.get(finish_reason)
    return ("incomplete", reason) if reason is not None else ("completed", None)


_UNSET: Any = object()


def _validate_scope(value: str | None, field_name: str = "tenant_id") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")
    return value


def _coalesce_lookup_scope(tenant_id: Any, owner_id: Any) -> str | None:
    t_val = None if tenant_id is _UNSET else _validate_scope(tenant_id, "tenant_id")
    o_val = None if owner_id is _UNSET else _validate_scope(owner_id, "owner_id")
    if tenant_id is not _UNSET and owner_id is not _UNSET:
        if t_val is not None and o_val is not None and t_val != o_val:
            raise ValueError("tenant_id and owner_id must match when both are provided")
        return t_val if t_val is not None else o_val
    if tenant_id is not _UNSET:
        return t_val
    if owner_id is not _UNSET:
        return o_val
    return None


class StatefulResponsesBridgeV3:
    """Bounded Responses history scoped by the authenticated tenant/owner ID."""

    def __init__(
        self, *, max_stored_responses: int = 512,
        ttl_seconds: float = 3600.0, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = index(max_stored_responses)
        self._ttl = float(ttl_seconds)
        if self._capacity < 0 or not isfinite(self._ttl) or self._ttl < 0:
            raise ValueError("response capacity and a finite TTL must be nonnegative")
        self._clock = clock
        self._lock = Lock()
        self._stored: OrderedDict[str, _StoredTurn] = OrderedDict()
        self._counts = dict.fromkeys(("stored_total", "hits", "misses", "evictions", "expired", "deletions"), 0)

    def _lookup(self, response_id: str, scope: str | None = None) -> _StoredTurn | None:
        with self._lock:
            saved = self._stored.get(response_id)
            if saved is not None and self._clock() >= saved.expires_at:
                del self._stored[response_id]
                self._counts["expired"] += 1
                saved = None
            if saved is None or saved.tenant_id != scope:
                self._counts["misses"] += 1
                return None
            self._stored.move_to_end(response_id)
            self._counts["hits"] += 1
            return saved

    def _expire_locked(self, now: float) -> None:
        expired = [key for key, item in self._stored.items() if now >= item.expires_at]
        for key in expired:
            del self._stored[key]
        self._counts["expired"] += len(expired)

    def resolve_request(
        self,
        body: Mapping[str, Any],
        tenant_id: str | None = _UNSET,
        *,
        owner_id: str | None = _UNSET,
    ) -> ResolvedResponsesTurnV3:
        """Resolve a Responses input while preserving compatible committed tokens."""
        effective_owner = _coalesce_lookup_scope(tenant_id, owner_id)
        if not isinstance(body, Mapping):
            raise ValueError("Responses body must be an object")
        new_messages = _input_messages(body.get("input"))
        previous_id = body.get("previous_response_id")
        previous = None
        if previous_id is not None:
            if not isinstance(previous_id, str):
                raise ValueError("previous_response_id must be text")
            previous = self._lookup(previous_id, effective_owner)
            if previous is None:
                raise KeyError(previous_id)

        prior = previous.record if previous is not None else None
        messages = [_clone_containers(m) for m in prior.full_messages] if prior is not None else []
        has_instructions = previous.has_instructions if previous is not None else False
        previous_instructions = messages[0] if has_instructions else None
        instructions_match = True
        if "instructions" in body:
            text = body["instructions"]
            if text is not None and not isinstance(text, str):
                raise ValueError("instructions must be text or null")
            instructions = {"role": "system", "content": text} if text is not None else None
            instructions_match = instructions == previous_instructions
            if has_instructions:
                del messages[0]
            if instructions is not None:
                messages.insert(0, instructions)
            has_instructions = instructions is not None

        prior_tools = list(prior.tools) if prior is not None and prior.tools is not None else None
        tools = _chat_tools(body["tools"]) if "tools" in body else (_clone_containers(prior_tools) if prior_tools is not None else None)
        tools_match = "tools" not in body or (
            _json_text(tools or [], sort_keys=True) == _json_text(prior_tools or [], sort_keys=True)
        )
        from models.inkling2_small.serving.chat_format import (
            _format_thinking_effort,
            coerce_effort_value,
            extract_current_turn_output_config_effort,
        )

        prior_effort = previous.reasoning_effort if previous is not None else None
        effort: Any = prior_effort
        raw_input_items = body.get("input")
        msg_oc_eff = extract_current_turn_output_config_effort(raw_input_items)
        raw_oc = body.get("output_config")
        if raw_oc is not None and not isinstance(raw_oc, Mapping):
            raise ValueError("output_config must be an object")
        top_oc_eff = coerce_effort_value(raw_oc.get("effort")) if raw_oc is not None else None
        top_req_eff = (
            coerce_effort_value(body["reasoning_effort"])
            if body.get("reasoning_effort") is not None
            else None
        )
        if "reasoning" in body:
            reasoning = body["reasoning"]
            if reasoning is not None and not isinstance(reasoning, Mapping):
                raise ValueError("reasoning must be an object")
            if reasoning is None:
                effort = None
            elif "effort" in reasoning:
                effort = coerce_effort_value(reasoning["effort"])
        if msg_oc_eff is not None:
            effort = msg_oc_eff
        elif top_req_eff is not None:
            effort = top_req_eff
        elif top_oc_eff is not None:
            effort = top_oc_eff

        max_tokens = body.get("max_output_tokens")
        if max_tokens is None:
            max_tokens = 4096
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        temperature = _optional_number(body.get("temperature"), "temperature")
        top_p = _optional_number(body.get("top_p"), "top_p")
        if top_p is not None and top_p > 1:
            raise ValueError("top_p must be between 0 and 1")
        model = body.get("model")
        effort_match = (effort == prior_effort) or (
            _format_thinking_effort(effort) == _format_thinking_effort(prior_effort)
        )
        can_reuse = (
            prior is not None and instructions_match and tools_match
            and effort_match and (model is None or model == prior.model)
        )

        return ResolvedResponsesTurnV3(
            messages=messages + new_messages,
            tools=tools,
            reasoning_effort=effort,
            response_format=_response_format(body.get("text")),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            store=bool(body.get("store", True)),
            previous_response_id=previous_id,
            prior_token_ids=prior.committed_token_ids if can_reuse else None,
            _has_instructions=has_instructions,
            _tenant_id=effective_owner,
        )

    def build_and_store_response(
        self,
        *,
        response_id: str | None = None,
        model: str,
        resolved: ResolvedResponsesTurnV3,
        content: str,
        reasoning_content: str = "",
        tool_calls: Sequence[Mapping[str, Any]] = (),
        finish_reason: str = "stop",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        committed_token_ids: Sequence[int] | None = None,
        tenant_id: str | None = _UNSET,
        owner_id: str | None = _UNSET,
        _output_items: list[dict[str, Any]] | None = None,
        _created_at: int | None = None,
    ) -> dict[str, Any]:
        """Build one completed Responses envelope and optionally save its transcript."""
        if tenant_id is _UNSET and owner_id is _UNSET:
            effective_owner = resolved._tenant_id
        else:
            if tenant_id is not _UNSET and owner_id is not _UNSET:
                t_val = _validate_scope(tenant_id, "tenant_id")
                o_val = _validate_scope(owner_id, "owner_id")
                if t_val is not None and o_val is not None and t_val != o_val:
                    raise ValueError("tenant_id and owner_id must match when both are provided")
                supplied = t_val if t_val is not None else o_val
            elif tenant_id is not _UNSET:
                supplied = _validate_scope(tenant_id, "tenant_id")
            else:
                supplied = _validate_scope(owner_id, "owner_id")
            if supplied != resolved._tenant_id:
                raise ValueError("tenant_id does not match resolved turn")
            effective_owner = supplied

        if response_id is None:
            response_id = f"resp_{uuid4().hex}"
        if not isinstance(response_id, str) or not response_id.startswith("resp_") or len(response_id) == 5:
            raise ValueError("response_id must start with resp_ and have a suffix")
        if not isinstance(content, str) or not isinstance(reasoning_content, str):
            raise ValueError("assistant content and reasoning must be text")
        used = tuple(index(value) for value in (prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens))
        if min(used) < 0:
            raise ValueError("token counts must be nonnegative")
        prompt, cached, completion, reasoning_count = used
        calls = [_call_to_chat(call) for call in tool_calls]
        status, incomplete_reason = _response_status(finish_reason)
        now = time.time()
        suffix = response_id[5:]

        output = _output_items
        if output is None:
            output = []
            if reasoning_content:
                output.append({
                    "id": f"rs_{suffix}", "type": "reasoning", "status": status,
                    "summary": [{"type": "summary_text", "text": reasoning_content}],
                })
            if content or not (calls or reasoning_content):
                output.append({
                    "id": f"msg_{suffix}", "type": "message", "role": "assistant", "status": status,
                    "content": [{"type": "output_text", "text": content, "annotations": []}],
                })
            for i, call in enumerate(calls):
                output.append({
                    "id": f"fc_{suffix}_{i}", "type": "function_call", "status": status,
                    "call_id": call["id"], **call["function"],
                })

        response = {
            "id": response_id, "object": "response", "created_at": int(now) if _created_at is None else _created_at, "model": model,
            "status": status, "previous_response_id": resolved.previous_response_id,
            "error": None,
            "incomplete_details": {"reason": incomplete_reason} if incomplete_reason is not None else None,
            "output": output,
            "usage": {
                "input_tokens": prompt, "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": completion, "output_tokens_details": {"reasoning_tokens": reasoning_count},
                "total_tokens": prompt + completion,
            },
        }

        if resolved.store and self._capacity and self._ttl:
            assistant: dict[str, Any] = {"role": "assistant", "content": content or (None if calls else "")}
            if reasoning_content:
                assistant["reasoning_content"] = reasoning_content
            if calls:
                assistant["tool_calls"] = _clone_containers(calls)
            record = StoredResponseRecord(
                response_id=response_id,
                created_at=now,
                model=model,
                full_messages=tuple(_clone_containers(m) for m in resolved.messages) + (assistant,),
                tools=tuple(_clone_containers(t) for t in resolved.tools) if resolved.tools is not None else None,
                committed_token_ids=tuple(index(t) for t in committed_token_ids) if committed_token_ids is not None else None,
                response_object=_clone_containers(response),
                owner_id=effective_owner,
            )
            with self._lock:
                clock_now = self._clock()
                self._expire_locked(clock_now)
                if response_id in self._stored:
                    raise ValueError("response_id is already stored")
                self._stored[response_id] = _StoredTurn(
                    record, clock_now + self._ttl, resolved.reasoning_effort, resolved._has_instructions, effective_owner,
                )
                self._counts["stored_total"] += 1
                if len(self._stored) > self._capacity:
                    self._evict_one_locked()

        return response

    def _evict_one_locked(self) -> None:
        held: dict[str | None, int] = {}
        for item in self._stored.values():
            held[item.tenant_id] = held.get(item.tenant_id, 0) + 1
        heaviest = max(held, key=held.__getitem__)
        for key, item in self._stored.items():
            if item.tenant_id == heaviest:
                del self._stored[key]
                break
        self._counts["evictions"] += 1

    def get_stored(
        self,
        response_id: str,
        tenant_id: str | None = _UNSET,
        *,
        owner_id: str | None = _UNSET,
    ) -> StoredResponseRecord | None:
        """Refresh LRU order and return a detached view of an unexpired response."""
        effective_owner = _coalesce_lookup_scope(tenant_id, owner_id)
        saved = self._lookup(response_id, effective_owner)
        if saved is None:
            return None
        record = saved.record
        return replace(
            record,
            full_messages=_clone_containers(record.full_messages),
            tools=_clone_containers(record.tools),
            response_object=_clone_containers(record.response_object),
        )

    def delete_stored(
        self,
        response_id: str,
        tenant_id: str | None = _UNSET,
        *,
        owner_id: str | None = _UNSET,
    ) -> bool:
        effective_owner = _coalesce_lookup_scope(tenant_id, owner_id)
        with self._lock:
            self._expire_locked(self._clock())
            saved = self._stored.get(response_id)
            if saved is None or saved.tenant_id != effective_owner:
                return False
            del self._stored[response_id]
            self._counts["deletions"] += 1
            return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._expire_locked(self._clock())
            return {"stored_responses": len(self._stored), **self._counts}
