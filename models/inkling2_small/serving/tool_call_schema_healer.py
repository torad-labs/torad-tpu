"""Validate tool calls and repair only lossless JSON spelling errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from math import isfinite
import re
from threading import Lock
from types import MappingProxyType
from typing import Any


_STATUSES = ("valid", "repaired_syntactic", "unknown_tool", "invalid_json", "schema_mismatch")
_JSON_WHITESPACE = " \r\n\t"
_CONTROL_ESCAPES = {"\n": r"\n", "\r": r"\r", "\t": r"\t"}
_TYPES = frozenset(("object", "array", "string", "boolean", "null", "number", "integer"))
_ASSERTIONS = frozenset(("type", "properties", "required", "enum", "items", "additionalProperties", "anyOf", "oneOf"))
_ANNOTATIONS = frozenset((
    "$schema", "$id", "$comment", "$defs", "definitions",
    "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly",
))
_SAFE_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,47}")


@dataclass(frozen=True)
class ToolCallAuditOutcome:
    call_id: str
    tool_name: str
    status: str
    strict: bool
    arguments_json: str
    error_code: str | None


class _InvalidJSON(ValueError):
    pass


class _UnsupportedSchema(ValueError):
    pass


def _reject_constant(_: str) -> Any:
    raise _InvalidJSON("non_finite_number")


def _finite_decimal(text: str) -> Decimal:
    # Keep precise JSON values for enum/integer checks, but reject numbers
    # that ordinary floating-point JSON readers would treat as infinity.
    if not isfinite(float(text)):
        raise _InvalidJSON("non_finite_number")
    return Decimal(text)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _InvalidJSON("duplicate_property")
        obj[key] = value
    return obj


def _parse(text: str) -> tuple[Any, str | None]:
    try:
        return json.loads(
            text, parse_constant=_reject_constant, parse_float=_finite_decimal,
            object_pairs_hook=_unique_object,
        ), None
    except _InvalidJSON as exc:
        return None, exc.args[0]
    except json.JSONDecodeError as exc:
        return None, "unterminated_string" if exc.msg.startswith("Unterminated string") else "invalid_json"
    except (ValueError, RecursionError, InvalidOperation, OverflowError):
        return None, "invalid_json"


def _lex_arguments(text: str, *, compact: bool = False) -> str:
    """Repair controls/commas, or compact whitespace in already parsed JSON."""
    output: list[str] = []
    in_string = escaped = changed = False
    previous = ""
    comma_at = None
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                previous = '"'
            elif not compact and char in _CONTROL_ESCAPES:
                output.append(_CONTROL_ESCAPES[char])
                changed = True
                continue
            output.append(char)
            continue

        if char in _JSON_WHITESPACE:
            if not compact:
                output.append(char)
            continue

        if not compact and char in "]}" and comma_at is not None:
            output[comma_at] = ""
            changed = True
        # Only a separator after a possible value can be a trailing comma.
        # In particular, do not "heal" {,}, [,], or doubled commas.
        comma_at = len(output) if not compact and char == "," and previous in (
            '"', "]", "}", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "l",
        ) else None
        if char == '"':
            in_string = True
        previous = char
        output.append(char)
    return "".join(output) if compact or changed else text


def _json_key(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, int):
        return ("number", value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("expected a JSON literal")
        return ("number", value)
    if isinstance(value, float) and isfinite(value):
        return ("number", Decimal(str(value)))
    if isinstance(value, str):
        return ("string", value)
    if isinstance(value, (list, tuple)):
        return ("array", tuple(_json_key(item) for item in value))
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return ("object", frozenset((key, _json_key(item)) for key, item in value.items()))
    raise ValueError("expected a JSON literal")


@dataclass(frozen=True)
class _Rule:
    types: tuple[str, ...]
    properties: Mapping[str, _Rule | bool]
    required: tuple[str, ...]
    enum: frozenset[tuple[Any, ...]] | None
    items: _Rule | bool
    additional: _Rule | bool
    any_of: tuple[_Rule | bool, ...]
    one_of: tuple[_Rule | bool, ...]


def _compile_schema(raw: Any) -> _Rule | bool:
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("expected schema")
    if raw.keys() - _ASSERTIONS - _ANNOTATIONS:
        raise _UnsupportedSchema()

    kinds = raw.get("type", ())
    if isinstance(kinds, str):
        kinds = (kinds,)
    if (
        not isinstance(kinds, (list, tuple))
        or any(not isinstance(kind, str) or kind not in _TYPES for kind in kinds)
        or ("type" in raw and not kinds)
    ):
        raise ValueError("invalid schema type")

    fields = raw.get("properties", {})
    if not isinstance(fields, Mapping) or not all(isinstance(field, str) for field in fields):
        raise ValueError("invalid properties")
    required = raw.get("required", ())
    if not isinstance(required, (list, tuple)) or not all(isinstance(field, str) for field in required):
        raise ValueError("invalid required")

    enum = None
    if "enum" in raw:
        values = raw["enum"]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("invalid enum")
        enum = frozenset(_json_key(value) for value in values)

    def branches(keyword: str) -> tuple[_Rule | bool, ...]:
        if keyword not in raw:
            return ()
        options = raw[keyword]
        if not isinstance(options, (list, tuple)) or not options:
            raise ValueError("empty schema branches")
        return tuple(_compile_schema(sub) for sub in options)

    return _Rule(
        tuple(kinds),
        MappingProxyType({field: _compile_schema(child) for field, child in fields.items()}),
        tuple(required),
        enum,
        _compile_schema(raw.get("items", True)),
        _compile_schema(raw.get("additionalProperties", True)),
        branches("anyOf"),
        branches("oneOf"),
    )


def _matches_type(value: Any, json_type: str) -> bool:
    if json_type == "integer":
        return type(value) is int or (isinstance(value, Decimal) and value == value.to_integral_value())
    if json_type == "number":
        return type(value) is int or isinstance(value, Decimal)
    return type(value) is {
        "null": type(None), "boolean": bool, "string": str, "array": list, "object": dict,
    }[json_type]


def _property_path(path: str, name: str) -> str:
    # Only declared, safely spelled field names enter telemetry. Never
    # include names discovered in arguments via additionalProperties.
    segment = name if _SAFE_FIELD.fullmatch(name) else "*"
    return segment if path == "$" else f"{path}.{segment}"


def _schema_error(rule: _Rule | bool, value: Any, path: str = "$") -> str | None:
    if rule is True:
        return None
    if rule is False:
        return f"schema_rejected:{path}"
    if rule.types and not any(_matches_type(value, kind) for kind in rule.types):
        return f"type_mismatch:{path}"
    if rule.enum is not None and _json_key(value) not in rule.enum:
        return f"enum_mismatch:{path}"

    if isinstance(value, dict):
        for key in rule.required:
            if key not in value:
                return f"missing_required_property:{_property_path(path, key)}"
        for key, child in rule.properties.items():
            if key in value:
                error = _schema_error(child, value[key], _property_path(path, key))
                if error is not None:
                    return error
        if rule.additional is not True:
            for key, item in value.items():
                if key not in rule.properties:
                    if rule.additional is False:
                        return f"unexpected_property:{path}"
                    error = _schema_error(rule.additional, item, _property_path(path, "*"))
                    if error is not None:
                        return error
    elif isinstance(value, list) and rule.items is not True:
        for position, item in enumerate(value):
            error = _schema_error(rule.items, item, f"{path}[{position}]")
            if error is not None:
                return error

    if rule.any_of and not any(_schema_error(child, value, path) is None for child in rule.any_of):
        return f"any_of_mismatch:{path}"
    if rule.one_of:
        matched = 0
        for child in rule.one_of:
            if _schema_error(child, value, path) is None:
                matched += 1
                if matched > 1:
                    break
        if matched != 1:
            return f"one_of_mismatch:{path}"
    return None


def _detach(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _detach(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach(item) for item in value)
    return value


class DeterministicToolCallHealerV3:
    """Audit a JSON Schema subset and repair only explicitly supported syntax."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._counts = dict.fromkeys(_STATUSES, 0)

    @staticmethod
    def compile_tools(tools: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
        """Compile nested Chat Completions or flat Responses/Anthropic tools.

        Unsupported assertions fail closed instead of partially validating a
        repaired call. Duplicate names are ambiguous and cannot be repaired.
        """
        compiled: dict[str, dict[str, Any]] = {}
        for tool in tools or ():
            if not isinstance(tool, Mapping):
                continue
            nested = tool.get("function")
            definition = nested if isinstance(nested, Mapping) else tool
            name = definition.get("name")
            if not isinstance(name, str) or not name:
                continue
            strict = definition.get("strict", tool.get("strict", False))
            previous = compiled.get(name)
            if previous is not None:
                compiled[name] = {
                    "strict": previous["strict"] or strict is not False,
                    "rule": False,
                    "schema_error": "duplicate_tool_schema",
                }
                continue
            spec = definition.get("parameters", definition.get("input_schema"))
            if spec is None:
                spec = {"type": "object"}
            rule: _Rule | bool = False
            error = None
            if type(strict) is not bool:
                strict, error = True, "invalid_tool_schema"
            else:
                try:
                    rule = _compile_schema(spec)
                except _UnsupportedSchema:
                    error = "unsupported_schema"
                except (TypeError, ValueError, InvalidOperation, RecursionError):
                    error = "invalid_tool_schema"
            compiled[name] = {"strict": strict, "rule": rule, "schema_error": error}
        return compiled

    def validate_and_heal_call(
        self,
        call: Mapping[str, Any],
        compiled_tools: Mapping[str, Mapping[str, Any]],
        *,
        allow_non_strict_syntactic_repair: bool = True,
    ) -> tuple[dict[str, Any], ToolCallAuditOutcome]:
        """Validate the original verbatim, or repair syntax and revalidate."""
        returned = _detach(call)
        if not isinstance(returned, dict):
            sentinel: dict[str, Any] = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
            audit = ToolCallAuditOutcome("", "", "invalid_json", False, "", "invalid_call")
            with self._lock:
                self._counts["invalid_json"] += 1
            return sentinel, audit
        nested = returned.get("function")
        target = nested if isinstance(nested, dict) else returned
        identifier = (
            returned.get("id") if target is nested
            else returned.get("call_id", returned.get("id"))
        )
        call_id = identifier if isinstance(identifier, str) else ""
        name = target.get("name")
        tool_name = name if isinstance(name, str) else ""
        arguments = target.get("arguments")
        text = arguments if isinstance(arguments, str) else ""
        tool = compiled_tools.get(tool_name)
        strict = bool(tool["strict"]) if tool is not None else False

        if tool is None:
            status, error = "unknown_tool", "unknown_tool"
        elif not isinstance(arguments, str):
            status, error = "invalid_json", "arguments_not_string"
        else:
            value, error = _parse(text)
            candidate = text
            if error is not None and not strict and allow_non_strict_syntactic_repair:
                candidate = _lex_arguments(text)
                if candidate != text:
                    value, error = _parse(candidate)
            if error is not None:
                status = "invalid_json"
            else:
                try:
                    error = tool["schema_error"] or _schema_error(tool["rule"], value)
                except (RecursionError, InvalidOperation):
                    error = "schema_validation_failed"
                if error is not None:
                    status = "schema_mismatch"
                elif candidate != text:
                    # Whitespace compaction is safe only after parsing. This
                    # preserves number spellings, escapes, and property order.
                    text = _lex_arguments(candidate, compact=True)
                    target["arguments"] = text
                    status = "repaired_syntactic"
                else:
                    status = "valid"

        audit = ToolCallAuditOutcome(call_id, tool_name, status, strict, text, error)
        with self._lock:
            self._counts[status] += 1
        return returned, audit

    def validate_and_heal_batch(
        self,
        tool_calls: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        allow_non_strict_syntactic_repair: bool = True,
    ) -> tuple[list[dict[str, Any]], tuple[ToolCallAuditOutcome, ...]]:
        compiled = self.compile_tools(tools)
        calls, audits = [], []
        for call in tool_calls:
            updated, audit = self.validate_and_heal_call(
                call, compiled, allow_non_strict_syntactic_repair=allow_non_strict_syntactic_repair,
            )
            calls.append(updated)
            audits.append(audit)
        return calls, tuple(audits)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return self._counts.copy()
