# cython: annotation_typing=False
"""Translate Anthropic message batches onto the scheduler's existing idle spool."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from torad_tpu.models.inkling2_small.chat import (
    coerce_effort_value,
    extract_current_turn_output_config_effort,
)
from torad_tpu.scheduler.policy.offline import (
    BatchJobSummaryV3,
    OfflineBatchIdleSpoolerV3,
    _MESSAGE_BATCH_MARKER as _CREATED_MARKER,
)


_MAX_REQUESTS = 10_000
_MAX_BATCH_BYTES = 64 * 1024 * 1024
_TERMINAL = {"completed", "failed", "cancelled", "expired"}
_UNLIMITED_EXPIRY = "9999-12-31T23:59:59Z"  # Durable spool has no automatic expiry unless batch_ttl_s is set.


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _string(value: Any, name: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{name} must be {'a nonempty string' if nonempty else 'a string'}")
    return value


def _text(value: Any, name: str) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a string or text blocks")
    parts = []
    for block in value:
        if not isinstance(block, Mapping) or block.get("type") != "text":
            raise ValueError(f"{name} accepts only text blocks")
        parts.append(_string(block.get("text"), f"{name} text"))
    return "\n".join(parts)


def _messages(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages = params.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    converted = []
    system = params.get("system")
    if system is not None and system != "" and system != []:
        converted.append({"role": "system", "content": _text(system, "system")})

    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") not in ("user", "assistant", "system"):
            raise ValueError("messages must have a user, assistant, or system role")
        role, content = message["role"], message.get("content")
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be a string or a list of blocks")

        text_parts, thought_parts, calls, results = [], [], [], []
        for block in content:
            if not isinstance(block, Mapping):
                raise ValueError("message content blocks must be objects")
            kind = block.get("type")
            if kind == "text":
                text_parts.append(_string(block.get("text"), "message text"))
            elif kind == "thinking" and role == "assistant":
                thought_parts.append(_string(block.get("thinking"), "thinking block"))
            elif kind == "tool_use" and role == "assistant":
                arguments = block.get("input", {})
                if not isinstance(arguments, Mapping):
                    raise ValueError("tool_use input must be an object")
                calls.append({
                    "id": _string(block.get("id"), "tool_use id", nonempty=True),
                    "type": "function",
                    "function": {
                        "name": _string(block.get("name"), "tool_use name", nonempty=True),
                        "arguments": _json(dict(arguments)),
                    },
                })
            elif kind == "tool_result" and role == "user":
                result = {
                    "role": "tool",
                    "tool_call_id": _string(block.get("tool_use_id"), "tool_result id", nonempty=True),
                    "content": _text(block.get("content", ""), "tool_result content"),
                }
                if "is_error" in block:
                    if type(block["is_error"]) is not bool:
                        raise ValueError("tool_result is_error must be a boolean")
                    result["is_error"] = block["is_error"]
                results.append(result)
            else:
                raise ValueError("unsupported content block for this message role")

        if results:
            converted.extend(results)
            if not text_parts:
                continue
        item = {"role": role, "content": "\n".join(text_parts)}
        if thought_parts:
            item["reasoning_content"] = "\n".join(thought_parts)
        if calls:
            item["tool_calls"] = calls
        converted.append(item)
    return converted


def _tools(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("tools must be a list")
    tools = []
    for tool in value:
        if not isinstance(tool, Mapping):
            raise ValueError("tool definitions must be objects")
        schema = tool.get("input_schema") or {"type": "object", "properties": {}}
        if not isinstance(schema, Mapping):
            raise ValueError("tool input_schema must be an object")
        tools.append({"type": "function", "function": {
            "name": _string(tool.get("name"), "tool name", nonempty=True),
            "description": _string(tool.get("description", ""), "tool description"),
            "parameters": dict(schema),
        }})
    return tools


def _coerce_batch_effort(val: Any) -> str | float:
    res = coerce_effort_value(val, strict_named=True)
    if res is None:
        raise ValueError("effort cannot be empty")
    return res


def _extract_batch_output_config_effort(container: Any) -> str | float | None:
    if not isinstance(container, Mapping):
        return None
    oc = container.get("output_config")
    if oc is None:
        return None
    if not isinstance(oc, Mapping):
        raise ValueError("output_config must be an object")
    if oc.get("effort") is None:
        return None
    return _coerce_batch_effort(oc["effort"])


def _reasoning_effort(params: Mapping[str, Any]) -> str | float | None:
    raw_msgs = params.get("messages")
    msg_eff = extract_current_turn_output_config_effort(raw_msgs, strict_named=True)
    top_oc_eff = _extract_batch_output_config_effort(params)
    thinking = params.get("thinking")
    if thinking is None:
        if msg_eff is not None:
            return msg_eff
        if params.get("reasoning_effort") is not None:
            return _coerce_batch_effort(params["reasoning_effort"])
        return top_oc_eff
    if not isinstance(thinking, Mapping):
        raise ValueError("thinking must be an object")
    kind = thinking.get("type")
    if isinstance(kind, str):
        kind = kind.lower()
    if kind == "disabled":
        if msg_eff is not None:
            return msg_eff
        if params.get("reasoning_effort") is not None:
            return _coerce_batch_effort(params["reasoning_effort"])
        return "none"
    if msg_eff is not None:
        return msg_eff
    if params.get("reasoning_effort") is not None:
        return _coerce_batch_effort(params["reasoning_effort"])
    if top_oc_eff is not None:
        return top_oc_eff
    if thinking.get("effort") is not None:
        return _coerce_batch_effort(thinking["effort"])
    if kind not in ("enabled", "adaptive"):
        raise ValueError("unsupported thinking type")
    budget = thinking.get("budget_tokens", 0)
    if type(budget) is not int or budget < 0:
        raise ValueError("thinking budget_tokens must be a nonnegative integer")
    if budget == 0:
        return "high"
    if budget <= 2048:
        return "low"
    if budget <= 8192:
        return "medium"
    return "high" if budget <= 24576 else "max"


def _openai_body(params: Mapping[str, Any]) -> dict[str, Any]:
    tokens = params.get("max_tokens")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if params.get("stream"):
        raise ValueError("batch requests cannot stream")
    body = {"max_tokens": tokens, "messages": _messages(params), "stream": False}
    if "model" in params:
        body["model"] = _string(params["model"], "model", nonempty=True)
    if params.get("tools") is not None:
        body["tools"] = _tools(params["tools"])
    effort = _reasoning_effort(params)
    if effort is not None:
        body["reasoning_effort"] = effort
    for field in ("temperature", "top_p"):
        if params.get(field) is not None:
            body[field] = params[field]
    stops = params.get("stop_sequences")
    if stops is not None:
        if not isinstance(stops, list) or not all(isinstance(stop, str) for stop in stops):
            raise ValueError("stop_sequences must be a list of strings")
        body["stop"] = stops
    return body


def _rfc3339(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace("+00:00", "Z")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("tool arguments contain a nonfinite number")
    return number


def _tool_input(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value, parse_float=_finite_json_float, parse_constant=_finite_json_float)
        except (ValueError, RecursionError):
            return {"_raw_arguments": value}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError("invalid tool call arguments")


def _message_from_chat(body: Mapping[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("chat completion has no choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("chat completion has no assistant message")
    blocks = []
    if message.get("reasoning_content"):
        blocks.append({"type": "thinking", "thinking": _string(message["reasoning_content"], "reasoning content"),
                       "signature": ""})  # Local reasoning does not have a Claude signature.
    if message.get("content"):
        blocks.append({"type": "text", "text": _string(message["content"], "assistant text")})
    for call in message.get("tool_calls") or ():
        function = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(function, Mapping):
            raise ValueError("invalid tool call in chat completion")
        blocks.append({
            "type": "tool_use", "id": _string(call.get("id"), "tool call id", nonempty=True),
            "name": _string(function.get("name"), "tool call name", nonempty=True),
            "input": _tool_input(function.get("arguments")),
        })

    finish = choice.get("finish_reason")
    stop_sequence = choice.get("stop_sequence", body.get("stop_sequence"))
    if finish in ("stop", "stop_sequence") and isinstance(stop_sequence, str) and stop_sequence:
        stop_reason = "stop_sequence"
    else:
        stop_sequence = None
        stop_reason = {"length": "max_tokens", "tool_calls": "tool_use",
                       "function_call": "tool_use", "content_filter": "refusal"}.get(finish, "end_turn")
    usage = body.get("usage") or {}
    if not isinstance(usage, Mapping):
        raise ValueError("invalid chat completion usage")
    tokens = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    if any(type(count) is not int or count < 0 for count in tokens):
        raise ValueError("invalid chat completion token counts")
    return {
        "id": _string(body.get("id"), "message id", nonempty=True), "type": "message", "role": "assistant",
        "model": _string(body.get("model"), "message model", nonempty=True), "content": blocks,
        "stop_reason": stop_reason, "stop_sequence": stop_sequence,
        "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
    }


def _api_error(message: str) -> dict[str, Any]:
    return {"type": "errored", "error": {"type": "api_error", "message": message}}


def _result_row(row: Mapping[str, Any]) -> dict[str, Any]:
    error = row.get("error")
    if isinstance(error, Mapping):
        result = _api_error(error.get("message") or "Batch item failed.")
    else:
        response = row.get("response")
        body = response.get("body") if isinstance(response, Mapping) else None
        try:
            if not isinstance(body, Mapping):
                raise ValueError("missing chat completion")
            result = {"type": "succeeded", "message": _message_from_chat(body)}
        except (TypeError, ValueError):
            result = _api_error("Invalid chat completion in batch result.")
    return {"custom_id": row["custom_id"], "result": result}


class AnthropicMessageBatchesAdapterV3:
    """Reuse the spool's transactions and lock, with no second queue or registry.

    The first body marks the protocol; the spool stores creation and completion
    timestamps durably. Numeric legacy markers retain their original clock offset.
    """

    def __init__(self, spooler: OfflineBatchIdleSpoolerV3, *, wall_clock: Callable[[], float] | None = None):
        self._spooler = spooler
        self._wall_clock = wall_clock

    def submit_message_batch(self, payload: Mapping[str, Any], *, batch_id: str | None = None) -> dict[str, Any]:
        with self._spooler._lock:
            self._spooler._ensure_open()
        requests = payload.get("requests") if isinstance(payload, Mapping) else None
        if not isinstance(requests, list) or not 0 < len(requests) <= _MAX_REQUESTS:
            raise ValueError(f"requests must be a list containing 1 to {_MAX_REQUESTS} items")
        created_at: float | bool = True if self._wall_clock is None else float(self._wall_clock())
        seen = set()
        lines = []
        total_bytes = 0
        for index, request in enumerate(requests):
            if not isinstance(request, Mapping) or not isinstance(request.get("params"), Mapping):
                raise ValueError(f"requests[{index}] must have custom_id and params")
            custom_id = _string(request.get("custom_id"), "custom_id", nonempty=True)
            if custom_id in seen:
                raise ValueError("duplicate custom_id")
            seen.add(custom_id)
            try:
                body = _openai_body(request["params"])
                if index == 0:
                    body[_CREATED_MARKER] = created_at
                line = _json({
                    "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body,
                })
                total_bytes += len(line.encode("utf-8")) + 1
                if total_bytes > _MAX_BATCH_BYTES:
                    raise ValueError(f"batch payload exceeds {_MAX_BATCH_BYTES} bytes")
                lines.append(line)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"requests[{index}]: {exc}") from exc
        if batch_id is None:
            batch_id = f"msgbatch_{uuid4().hex}"
        summary = self._spooler.submit_jsonl_batch("\n".join(lines), batch_id=batch_id)
        return self._format_stored(summary, created_at)

    @staticmethod
    def format_batch_status(summary: BatchJobSummaryV3, *, expires_at: str | None = None) -> dict[str, Any]:
        """Format a summary whose timestamps are expressed as Unix seconds."""
        ended = summary.status in _TERMINAL
        remaining = summary.total_requests - summary.completed_requests - summary.failed_requests
        ended_at = None if summary.completed_at is None else _rfc3339(summary.completed_at)
        if expires_at is None:
            expires_at = _UNLIMITED_EXPIRY if summary.expires_at is None else _rfc3339(summary.expires_at)
        return {
            "id": summary.batch_id, "type": "message_batch",
            "processing_status": "ended" if ended else "in_progress",
            "request_counts": {
                "processing": 0 if ended else remaining,
                "succeeded": summary.completed_requests,
                "errored": summary.failed_requests,
                "canceled": remaining if summary.status == "cancelled" else 0,
                "expired": remaining if summary.status == "expired" else 0,
            },
            "created_at": _rfc3339(summary.created_at), "ended_at": ended_at,
            "expires_at": expires_at, "archived_at": None,
            "cancel_initiated_at": ended_at if summary.status == "cancelled" else None,
            "results_url": f"/v1/messages/batches/{quote(summary.batch_id, safe='')}/results" if ended else None,
        }

    def _format_stored(self, summary: BatchJobSummaryV3, created_at: float | bool) -> dict[str, Any]:
        if created_at is True:
            return self.format_batch_status(summary)
        ended_at = None
        if summary.completed_at is not None:
            if summary.completed_at >= 1_000_000_000.0:
                ended_at = max(created_at, summary.completed_at)
            else:
                ended_at = created_at + (summary.completed_at - summary.created_at)
        persisted_expires = None
        if summary.expires_at is not None:
            if summary.expires_at >= 1_000_000_000.0:
                persisted_expires = max(created_at, summary.expires_at)
            else:
                persisted_expires = created_at + (summary.expires_at - summary.created_at)
        return self.format_batch_status(
            replace(summary, created_at=created_at, completed_at=ended_at, expires_at=persisted_expires),
        )

    def _check_marker_locked(self, batch_id: str) -> float | bool:
        spooler = self._spooler
        row = spooler._db.execute(
            "SELECT body FROM items WHERE batch_id = ? ORDER BY id LIMIT 1",
            (batch_id,),
        ).fetchone()
        stamp = None if row is None else json.loads(row[0]).get(_CREATED_MARKER)
        if stamp is True:
            return True
        if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
            raise KeyError(batch_id)
        return float(stamp)

    def _lookup_locked(self, batch_id: str, *, sweep: bool = True) -> tuple[BatchJobSummaryV3, float | bool]:
        spooler = self._spooler
        spooler._ensure_open_locked()
        if sweep:
            with spooler._write():
                spooler._expire_stale_locked(spooler._now())
        summary = spooler._job(batch_id)
        return summary, self._check_marker_locked(batch_id)

    def _lookup(self, batch_id: str) -> tuple[BatchJobSummaryV3, float | bool]:
        with self._spooler._lock:
            return self._lookup_locked(batch_id)

    def get_message_batch(self, batch_id: str) -> dict[str, Any]:
        return self._format_stored(*self._lookup(batch_id))

    def cancel_message_batch(self, batch_id: str) -> dict[str, Any]:
        spooler = self._spooler
        with spooler._lock:
            _, created_at = self._lookup_locked(batch_id, sweep=False)
            return self._format_stored(spooler.cancel_batch(batch_id), created_at)

    def expire_message_batch(self, batch_id: str) -> dict[str, Any]:
        spooler = self._spooler
        with spooler._lock:
            _, created_at = self._lookup_locked(batch_id, sweep=False)
            return self._format_stored(spooler.expire_batch(batch_id), created_at)

    def export_message_batch_results_jsonl(self, batch_id: str) -> str:
        spooler = self._spooler
        with spooler._lock:
            summary, rows = spooler._export_snapshot_locked(batch_id)
            self._check_marker_locked(batch_id)
            outcomes: list[dict[str, Any]] = []
            include_terminal = summary.status in ("cancelled", "expired")
            fallback_type = "canceled" if summary.status == "cancelled" else "expired"
            for row in rows:
                state = row["state"]
                if state in ("completed", "failed"):
                    error = row["error"]
                    outcomes.append(_result_row({
                        "custom_id": row["custom_id"],
                        "response": {"status_code": 200, "body": json.loads(row["response_body"])}
                        if error is None else None,
                        "error": {"code": "batch_item_failed", "message": error} if error is not None else None,
                    }))
                elif include_terminal:
                    terminal_type = "canceled" if state == "cancelled" else ("expired" if state == "expired" else fallback_type)
                    outcomes.append({"custom_id": row["custom_id"], "result": {"type": terminal_type}})
        return "".join(_json(row) + "\n" for row in outcomes)
