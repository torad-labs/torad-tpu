# cython: annotation_typing=False
"""Normalize OpenAI response formats and validate completed assistant JSON."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from threading import Lock
from typing import Any

from . import structured_json_schema_sampler as sampler


_MAX_SCHEMA_DEPTH = 64
_CHILD_KEYWORDS = frozenset(("properties", "additionalProperties", "items", "anyOf", "oneOf"))
_STRUCTURAL_KEYWORDS = _CHILD_KEYWORDS | {"minimum", "maximum"}


class ResponseFormatValidationError(ValueError):
    """The request does not specify a supported response format or schema."""


@dataclass(frozen=True)
class NormalizedResponseFormatPlanV3:
    mode: str
    schema_name: str | None
    json_schema: dict[str, Any] | None
    strict: bool
    system_instruction_hint: str | None


@dataclass(frozen=True)
class ValidatedStructuredOutputV3:
    raw_text: str
    clean_json_text: str | None
    parsed_value: Any
    valid: bool
    stripped_markdown_fence: bool
    validation_error: str | None


def _copy_schema(value: Any, ancestors: set[int], depth: int = 0) -> Any:
    """Detach JSON data, checking the current path rather than shared references."""
    if depth > _MAX_SCHEMA_DEPTH:
        raise ResponseFormatValidationError("JSON schema is too deeply nested")
    if isinstance(value, (dict, list)):
        identity = id(value)
        if identity in ancestors:
            raise ResponseFormatValidationError("JSON schema must not be cyclic")
        ancestors.add(identity)
        try:
            if isinstance(value, list):
                return [_copy_schema(item, ancestors, depth + 1) for item in value]
            if not all(isinstance(key, str) for key in value):
                raise ResponseFormatValidationError("JSON schema object keys must be strings")
            return {key: _copy_schema(item, ancestors, depth + 1) for key, item in value.items()}
        finally:
            ancestors.remove(identity)
    if value is None or type(value) in (str, bool, int) or (type(value) is float and math.isfinite(value)):
        return value
    raise ResponseFormatValidationError("schema must contain only finite JSON values")


@dataclass(frozen=True)
class _Rule:
    local: sampler._Rule
    properties: dict[str, _Rule]
    additional: bool | _Rule
    items: _Rule | None
    any_of: tuple[_Rule, ...]
    one_of: tuple[_Rule, ...]
    minimum: int | float | None
    maximum: int | float | None


def _branches(schema: dict[str, Any], key: str, strict: bool) -> tuple[_Rule, ...]:
    if key not in schema:
        return ()
    options = schema[key]
    if not isinstance(options, list) or not options:
        raise ResponseFormatValidationError(f"{key} must contain at least one schema")
    return tuple(_compile_rule(option, strict) for option in options)


def _numeric_bound(schema: dict[str, Any], key: str) -> int | float | None:
    if key not in schema:
        return None
    value = schema[key]
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        raise ResponseFormatValidationError(f"{key} must be a finite number")
    return value


def _compile_rule(schema: Any, strict: bool) -> _Rule:
    """Use sampler assertions at each node, extending recursion with numeric bounds."""
    if not isinstance(schema, dict):
        raise ResponseFormatValidationError("expected a JSON schema object")
    # The sampler owns node-local type, literal, required-key and array-size
    # rules. This layer traverses children so bounds also affect anyOf/oneOf.
    try:
        local = sampler._compile({key: value for key, value in schema.items() if key not in _STRUCTURAL_KEYWORDS}, False)
    except ValueError as exc:
        raise ResponseFormatValidationError(str(exc)) from exc

    fields = schema.get("properties", {})
    if not isinstance(fields, dict):
        raise ResponseFormatValidationError("properties must be an object with string keys")
    properties = {key: _compile_rule(child, strict) for key, child in fields.items()}
    additional = schema.get("additionalProperties", True)
    if isinstance(additional, dict):
        additional = _compile_rule(additional, strict)
    elif type(additional) is not bool:
        raise ResponseFormatValidationError("additionalProperties must be a boolean or schema")
    items = _compile_rule(schema["items"], strict) if "items" in schema else None
    any_of = _branches(schema, "anyOf", strict)
    one_of = _branches(schema, "oneOf", strict)
    # Match the sampler's strict-object convention for declared fields.
    if strict and (
        "properties" in schema or "required" in schema
        or ("object" in local.types and not any_of and not one_of and "const" not in schema and "enum" not in schema)
    ):
        additional = False

    minimum = _numeric_bound(schema, "minimum")
    maximum = _numeric_bound(schema, "maximum")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ResponseFormatValidationError("numeric bounds must be ordered")
    return _Rule(local, properties, additional, items, any_of, one_of, minimum, maximum)


def _violation(rule: _Rule, value: Any, path: str) -> str | None:
    errors = sampler._validate(rule.local, value, path)
    if errors:
        return errors[0]
    if type(value) in (int, float):
        if rule.minimum is not None and value < rule.minimum:
            return f"{path}: below minimum"
        if rule.maximum is not None and value > rule.maximum:
            return f"{path}: above maximum"
    elif isinstance(value, dict):
        for key, item in value.items():
            child = rule.properties.get(key, rule.additional)
            if child is not True:
                child_path = f"{path}[{sampler._compact_json(key)}]"
                if child is False:
                    return f"{child_path}: additional property is not allowed"
                error = _violation(child, item, child_path)
                if error is not None:
                    return error
    elif isinstance(value, list) and rule.items is not None:
        for index, item in enumerate(value):
            error = _violation(rule.items, item, f"{path}[{index}]")
            if error is not None:
                return error
    if rule.any_of and not any(_violation(child, value, path) is None for child in rule.any_of):
        return f"{path}: no anyOf branch matches"
    if rule.one_of:
        matches = 0
        for child in rule.one_of:
            if _violation(child, value, path) is None:
                matches += 1
                if matches > 1:
                    break
        if matches != 1:
            return f"{path}: expected exactly one matching oneOf branch"
    return None


def _extract(plan: NormalizedResponseFormatPlanV3, text: str) -> ValidatedStructuredOutputV3:
    if plan.mode == "text":
        return ValidatedStructuredOutputV3(text, None, None, True, False, None)

    fence = sampler._FENCE.fullmatch(text)
    clean = (text if fence is None else fence.group(1)).strip(sampler._WS)
    try:
        value = json.loads(
            clean, parse_float=sampler._parse_float, parse_constant=sampler._reject_constant,
            object_pairs_hook=sampler._unique_object,
        )
    except (ValueError, RecursionError) as exc:
        return ValidatedStructuredOutputV3(text, None, None, False, False, f"invalid JSON: {exc}")

    error = None
    if plan.mode == "json_object":
        if not isinstance(value, dict):
            error = "$: expected object"
    else:
        try:
            error = _violation(_compile_rule(plan.json_schema, plan.strict), value, "$")
        except (ResponseFormatValidationError, RecursionError) as exc:
            error = str(exc)
    return ValidatedStructuredOutputV3(text, clean, value, error is None, fence is not None, error)


class ResponseFormatAndJSONCoordinatorV3:
    """Create detached per-request plans; retain only aggregate counters."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._counts = dict.fromkeys((
            "plans_resolved", "outputs_validated", "valid_outputs",
            "invalid_outputs", "markdown_fences_stripped",
        ), 0)

    def _resolve(self, response_format: Any, *, flat_schema: bool) -> NormalizedResponseFormatPlanV3:
        if response_format is None:
            mode = "text"
        elif isinstance(response_format, dict):
            mode = response_format.get("type")
        else:
            raise ResponseFormatValidationError("response format must be an object")

        if mode == "text":
            plan = NormalizedResponseFormatPlanV3(mode, None, None, False, None)
        elif mode == "json_object":
            plan = NormalizedResponseFormatPlanV3(
                mode, None, None, False, "Respond with a raw JSON object (no Markdown fences).",
            )
        elif mode == "json_schema":
            wrapper = response_format.get("json_schema", response_format if flat_schema else None)
            if not isinstance(wrapper, dict):
                raise ResponseFormatValidationError("json_schema must contain a schema object")
            name, schema, strict = wrapper.get("name"), wrapper.get("schema"), wrapper.get("strict", False)
            if not isinstance(name, str) or not name.strip():
                raise ResponseFormatValidationError("json_schema requires a nonempty name")
            if not isinstance(schema, dict):
                raise ResponseFormatValidationError("json_schema requires a schema object")
            if type(strict) is not bool:
                raise ResponseFormatValidationError("json_schema strict must be boolean")
            schema = _copy_schema(schema, set())
            _compile_rule(schema, strict)
            try:
                hint = "Respond with raw JSON matching this schema (no Markdown fences): " + sampler._compact_json(schema)
            except ValueError as exc:
                raise ResponseFormatValidationError(str(exc)) from exc
            plan = NormalizedResponseFormatPlanV3(mode, name, schema, strict, hint)
        else:
            raise ResponseFormatValidationError("unsupported response format type")

        with self._lock:
            self._counts["plans_resolved"] += 1
        return plan

    def resolve_openai_chat(self, response_format: Any) -> NormalizedResponseFormatPlanV3:
        return self._resolve(response_format, flat_schema=False)

    def resolve_openai_responses(self, text_param: Any) -> NormalizedResponseFormatPlanV3:
        if text_param is not None and not isinstance(text_param, dict):
            raise ResponseFormatValidationError("Responses text must be an object")
        return self._resolve(None if text_param is None else text_param.get("format"), flat_schema=True)

    def validate_and_extract_output(
        self, plan: NormalizedResponseFormatPlanV3, text: str,
    ) -> ValidatedStructuredOutputV3:
        result = _extract(plan, text)
        with self._lock:
            self._counts["outputs_validated"] += 1
            self._counts["valid_outputs" if result.valid else "invalid_outputs"] += 1
            self._counts["markdown_fences_stripped"] += int(result.stripped_markdown_fence)
        return result

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._counts.copy()
