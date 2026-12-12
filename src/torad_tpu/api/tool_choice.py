# cython: annotation_typing=False
"""Normalize tool choice across local Chat, Responses, and Messages endpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any


_MODES = ("none", "auto", "required", "named")


class ToolChoiceConstraintError(ValueError):
    """An unsupported request choice or an unsatisfied assistant constraint."""


@dataclass(frozen=True)
class NormalizedToolChoicePlanV3:
    mode: str
    forced_tool_name: str | None
    allow_parallel_calls: bool
    effective_tools: tuple[dict[str, Any], ...]
    jump_forward_prefix_text: str | None
    stop_after_first_tool_call: bool


@dataclass(frozen=True)
class PostprocessedToolTurnV3:
    text: str
    tool_calls: tuple[dict[str, Any], ...]
    clamped_parallel_count: int
    stripped_forbidden_count: int
    constraint_satisfied: bool
    violation_reason: str | None


def _detach(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _detach(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach(item) for item in value)
    return value


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _tools_by_name(tools: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Normalize the function schemas consumed by the grammar and healer."""
    if tools is None:
        return {}
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)):
        raise ToolChoiceConstraintError("tools must be a sequence of function declarations")
    normalized = {}
    for tool in tools:
        if not isinstance(tool, Mapping) or tool.get("type") not in (None, "function", "custom"):
            raise ToolChoiceConstraintError("only function tool declarations are supported")
        definition = tool.get("function", tool)
        name = _name(definition.get("name")) if isinstance(definition, Mapping) else None
        if name is None:
            raise ToolChoiceConstraintError("a tool declaration requires a nonempty name")
        if name in normalized:
            raise ToolChoiceConstraintError("duplicate tool name")
        function = {key: _detach(definition[key]) for key in ("name", "description", "strict") if key in definition}
        if "strict" not in function and "strict" in tool:
            function["strict"] = _detach(tool["strict"])
        if "parameters" in definition:
            function["parameters"] = _detach(definition["parameters"])
        elif "input_schema" in definition:
            function["parameters"] = _detach(definition["input_schema"])
        normalized[name] = {"type": "function", "function": function}
    return normalized


def _openai_choice(choice: Any, *, flat: bool) -> tuple[str | None, str | None]:
    if choice is None:
        return None, None
    if isinstance(choice, str) and choice in ("none", "auto", "required"):
        return choice, None
    if isinstance(choice, Mapping) and choice.get("type") == "function":
        target = choice.get("function", choice if flat else None)
        return "named", _name(target.get("name")) if isinstance(target, Mapping) else None
    raise ToolChoiceConstraintError("invalid OpenAI tool_choice")


def _call_name(call: Any) -> str | None:
    if not isinstance(call, Mapping):
        return None
    function = call.get("function", call)
    return _name(function.get("name")) if isinstance(function, Mapping) else None


class ToolChoiceAndParallelGovernorV3:
    """Resolve per-turn constraints; only aggregate counts persist.

    The named jump-forward text uses the public hint envelope. A decoder
    that consumes native Inkling grammar tokens must render the hint into
    its native control marker and argument-key spelling before injection.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._counts = {
            "plans_resolved": 0, "postprocessed_turns": 0, "clamped_parallel_calls": 0,
            "stripped_forbidden_calls": 0, "constraint_violations": 0,
            **{f"plans_{mode}": 0 for mode in _MODES},
        }

    def _resolve(
        self, tools: Sequence[Mapping[str, Any]] | None, mode: str | None,
        forced: str | None, allow_parallel: bool,
    ) -> NormalizedToolChoicePlanV3:
        if type(allow_parallel) is not bool:
            raise ToolChoiceConstraintError("parallel_tool_calls must be boolean")
        declarations = {} if mode == "none" else _tools_by_name(tools)
        if mode is None:
            mode = "auto" if declarations else "none"
        if mode == "required" and not declarations:
            raise ToolChoiceConstraintError("required tool_choice needs at least one tool")
        prefix = None
        if mode == "named":
            if forced is None or forced not in declarations:
                raise ToolChoiceConstraintError("named tool_choice must identify a declared tool")
            effective = (declarations[forced],)
            prefix = '<tool_call>\n{"name": ' + json.dumps(forced, ensure_ascii=False) + ', "arguments": '
        else:
            effective = tuple(declarations.values())
        result = NormalizedToolChoicePlanV3(
            mode, forced, allow_parallel, effective, prefix, bool(effective) and not allow_parallel,
        )
        with self._lock:
            self._counts["plans_resolved"] += 1
            self._counts[f"plans_{mode}"] += 1
        return result

    def resolve_openai_chat(
        self, tools: Sequence[Mapping[str, Any]] | None, tool_choice: Any = None,
        *, parallel_tool_calls: bool = True,
    ) -> NormalizedToolChoicePlanV3:
        mode, name = _openai_choice(tool_choice, flat=False)
        return self._resolve(tools, mode, name, parallel_tool_calls)

    def resolve_openai_responses(
        self, tools: Sequence[Mapping[str, Any]] | None, tool_choice: Any = None,
        *, parallel_tool_calls: bool = True,
    ) -> NormalizedToolChoicePlanV3:
        mode, name = _openai_choice(tool_choice, flat=True)
        return self._resolve(tools, mode, name, parallel_tool_calls)

    def resolve_anthropic_messages(
        self, tools: Sequence[Mapping[str, Any]] | None, tool_choice: Any = None,
    ) -> NormalizedToolChoicePlanV3:
        if tool_choice is None:
            return self._resolve(tools, None, None, True)
        if not isinstance(tool_choice, Mapping):
            raise ToolChoiceConstraintError("invalid Anthropic tool_choice")
        mode = tool_choice.get("type")
        if mode not in ("none", "auto", "any", "tool"):
            raise ToolChoiceConstraintError("invalid Anthropic tool_choice")
        disable = tool_choice.get("disable_parallel_tool_use", False)
        if type(disable) is not bool:
            raise ToolChoiceConstraintError("disable_parallel_tool_use must be boolean")
        if mode == "tool":
            return self._resolve(tools, "named", _name(tool_choice.get("name")), not disable)
        return self._resolve(tools, "required" if mode == "any" else mode, None, not disable)

    def postprocess_assistant_output(
        self, plan: NormalizedToolChoicePlanV3, *, text: str,
        tool_calls: Sequence[Mapping[str, Any]], strict: bool = False,
    ) -> PostprocessedToolTurnV3:
        """Filter by declared name, then keep the first valid call when serial.

        The parallel count is the original call count minus one when a call
        survives a clamp; it can overlap with the forbidden-name count.
        Argument validation stays with the structured grammar/schema healer.
        """
        reason = None
        clamped = 0
        calls = []
        total = len(tool_calls)
        if plan.mode == "none":
            stripped = total
            if strict and stripped:
                reason = "tool_calls_forbidden"
        else:
            allowed = (
                {plan.forced_tool_name} - {None} if plan.mode == "named"
                else {_call_name(tool) for tool in plan.effective_tools} - {None}
            )
            calls = [call for call in tool_calls if _call_name(call) in allowed]
            stripped = total - len(calls)
            if plan.mode == "required" and not calls:
                reason = "required_tool_call_missing"
            elif plan.mode == "named":
                if not total:
                    reason = "forced_tool_call_missing"
                elif not calls or (strict and stripped):
                    reason = "wrong_tool_called"
            if not plan.allow_parallel_calls and calls and total > 1:
                calls = calls[:1]
                clamped = total - 1

        with self._lock:
            self._counts["postprocessed_turns"] += 1
            self._counts["clamped_parallel_calls"] += clamped
            self._counts["stripped_forbidden_calls"] += stripped
            self._counts["constraint_violations"] += int(reason is not None)
        if strict and reason is not None:
            raise ToolChoiceConstraintError(reason)
        return PostprocessedToolTurnV3(text, tuple(_detach(call) for call in calls), clamped, stripped,
                                       reason is None, reason)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._counts.copy()
