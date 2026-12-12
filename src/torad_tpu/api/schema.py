"""OpenAI structured response validation and deterministic JSON jump drafts.

Feed assistant content only, after the caller has separated any thinking stream.
Drafts choose a compact spelling for forced syntax and order closed, all-required
objects by their property declarations. Validation does not require that order.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from inspect import signature
from math import isfinite
from operator import index
from types import MappingProxyType
from typing import Any


_TYPES = frozenset(("string", "integer", "number", "boolean", "null", "array", "object"))
_ASSERTIONS = frozenset((
    "type", "properties", "required", "additionalProperties", "items",
    "minItems", "maxItems", "enum", "const", "anyOf", "oneOf",
))
_ANNOTATIONS = frozenset((
    "$schema", "$id", "$comment", "title", "description", "default",
    "examples", "deprecated", "readOnly", "writeOnly",
))
_WS = " \t\r\n"
_HEX = frozenset("0123456789abcdefABCDEF")
_NUMBER_CHARS = frozenset("0123456789.eE+-")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_WORDS = {"t": "true", "f": "false", "n": "null"}
_FENCE = re.compile(
    r"[ \t\r\n]*\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*\x60{3}[ \t\r\n]*",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class _Rule:
    types: tuple[str, ...]
    properties: Mapping[str, _Rule]
    required_keys: tuple[str, ...]
    additional_properties: bool | _Rule
    items: _Rule | None
    min_items: int
    max_items: int | None
    enum: frozenset[tuple[Any, ...]] | None
    const: tuple[Any, ...] | None
    any_of: tuple[_Rule, ...]
    one_of: tuple[_Rule, ...]
    fixed_keys: tuple[tuple[str, str], ...] | None
    literal_text: str = ""


@dataclass(frozen=True)
class CompiledResponseSchemaV3:
    """A detached response rule tree with object properties in declaration order."""

    mode: str
    name: str | None
    strict: bool
    root: _Rule

    @property
    def properties(self) -> Mapping[str, _Rule]:
        return self.root.properties

    @property
    def required_keys(self) -> tuple[str, ...]:
        return self.root.required_keys

    @property
    def additional_properties(self) -> bool | _Rule:
        return self.root.additional_properties

    @property
    def deterministic_key_openings(self) -> tuple[str, ...]:
        return tuple(
            ("{" if i == 0 else ",") + prefix
            for i, (_, prefix) in enumerate(self.root.fixed_keys or ())
        )


@dataclass(frozen=True)
class SchemaValidationVerdict:
    valid: bool
    parsed_value: Any
    errors: tuple[str, ...]
    stripped_markdown_fence: bool = False


def _json_key(value: Any) -> tuple[Any, ...]:
    """Hash JSON values by kind, so False never equals 0, even when nested."""
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("non-finite JSON number")
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    if isinstance(value, list):
        return ("array", tuple(_json_key(item) for item in value))
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return ("object", frozenset((key, _json_key(item)) for key, item in value.items()))
    raise ValueError("enum and const must contain JSON values")


def _compact_json(value: Any) -> str:
    # ASCII escapes let a byte-level tokenizer split the draft without breaking UTF-8.
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _matches_type(value: Any, kind: str) -> bool:
    if kind == "integer":
        return type(value) is int or (type(value) is float and value.is_integer())
    if kind == "number":
        return type(value) is int or (type(value) is float and isfinite(value))
    if kind == "null":
        return value is None
    return type(value) is {
        "string": str, "boolean": bool, "array": list, "object": dict,
    }[kind]


def _validate(rule: _Rule, value: Any, path: str) -> list[str]:
    if rule.types and not any(_matches_type(value, kind) for kind in rule.types):
        return [f"{path}: expected {' or '.join(rule.types)}"]
    errors = []
    if rule.enum is not None or rule.const is not None:
        literal = _json_key(value)
        if rule.enum is not None and literal not in rule.enum:
            errors.append(f"{path}: value is not in enum")
        if rule.const is not None and literal != rule.const:
            errors.append(f"{path}: value does not match const")

    if isinstance(value, dict):
        for key in rule.required_keys:
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        for key, item in value.items():
            child = rule.properties.get(key, rule.additional_properties)
            child_path = f"{path}[{_compact_json(key)}]"
            if child is False:
                errors.append(f"{child_path}: additional property is not allowed")
            elif isinstance(child, _Rule):
                errors.extend(_validate(child, item, child_path))
    elif isinstance(value, list):
        if len(value) < rule.min_items:
            errors.append(f"{path}: fewer than {rule.min_items} items")
        if rule.max_items is not None and len(value) > rule.max_items:
            errors.append(f"{path}: more than {rule.max_items} items")
        if rule.items is not None:
            for i, item in enumerate(value):
                errors.extend(_validate(rule.items, item, f"{path}[{i}]"))

    if rule.any_of and not any(not _validate(child, value, path) for child in rule.any_of):
        errors.append(f"{path}: no anyOf branch matches")
    if rule.one_of and sum(not _validate(child, value, path) for child in rule.one_of) != 1:
        errors.append(f"{path}: expected exactly one matching oneOf branch")
    return errors


def _compile(raw: Any, strict: bool) -> _Rule:
    if not isinstance(raw, Mapping):
        raise ValueError("expected a JSON schema object")
    unknown = raw.keys() - _ASSERTIONS - _ANNOTATIONS
    if unknown:
        raise ValueError(f"unsupported JSON schema keyword: {next(iter(unknown))!r}")

    kinds = raw.get("type", ())
    if isinstance(kinds, str):
        kinds = (kinds,)
    if not isinstance(kinds, (tuple, list)) or any(
        not isinstance(kind, str) or kind not in _TYPES for kind in kinds
    ) or ("type" in raw and not kinds):
        raise ValueError("type must be a JSON type or a nonempty array of types")
    kinds = tuple(dict.fromkeys(kinds))
    fields = raw.get("properties", {})
    if not isinstance(fields, Mapping) or not all(isinstance(key, str) for key in fields):
        raise ValueError("properties must be an object with string keys")
    properties = MappingProxyType({key: _compile(child, strict) for key, child in fields.items()})
    required = raw.get("required", ())
    if not isinstance(required, (tuple, list)) or not all(isinstance(key, str) for key in required):
        raise ValueError("required must be an array of property names")
    required = tuple(dict.fromkeys(required))

    def branches(keyword):
        if keyword not in raw:
            return ()
        options = raw[keyword]
        if not isinstance(options, (list, tuple)) or not options:
            raise ValueError(f"{keyword} must contain at least one schema")
        return tuple(_compile(option, strict) for option in options)

    any_of = branches("anyOf")
    one_of = branches("oneOf")
    additional = raw.get("additionalProperties", True)
    if isinstance(additional, Mapping):
        additional = _compile(additional, strict)
    elif type(additional) is not bool:
        raise ValueError("additionalProperties must be a boolean or schema")
    if strict and (
        "properties" in raw or "required" in raw
        or ("object" in kinds and not any_of and not one_of and "const" not in raw and "enum" not in raw)
    ):
        additional = False

    minimum = raw.get("minItems", 0)
    maximum = raw.get("maxItems")
    if type(minimum) is not int or minimum < 0 or (
        "maxItems" in raw and (type(maximum) is not int or maximum < minimum)
    ):
        raise ValueError("array bounds must be ordered nonnegative integers")

    enum_values = raw.get("enum")
    enum = None
    if "enum" in raw:
        if not isinstance(enum_values, (tuple, list)) or not enum_values:
            raise ValueError("enum must be a nonempty array")
        enum = frozenset(_json_key(value) for value in enum_values)
    const = _json_key(raw["const"]) if "const" in raw else None
    fixed = None
    if additional is False and properties.keys() == set(required) and not any_of and not one_of:
        fixed = tuple((key, _compact_json(key) + ":") for key in properties)

    rule = _Rule(
        kinds, properties, required, additional,
        _compile(raw["items"], strict) if "items" in raw else None,
        minimum, maximum, enum, const, any_of, one_of, fixed,
    )
    if const is not None:
        witnesses = (raw["const"],)
    elif enum is not None and len(enum) == 1:
        witnesses = enum_values[:1]
    elif kinds == ("null",):
        witnesses = (None,)
    else:
        witnesses = ()
    if witnesses and not _validate(rule, witnesses[0], "$"):
        return replace(rule, literal_text=_compact_json(witnesses[0]))
    return rule


def parse_openai_response_format(
    response_format: Mapping[str, Any] | None,
) -> CompiledResponseSchemaV3 | None:
    """Compile an OpenAI response format; unsupported schema assertions fail closed."""
    if response_format is None:
        return None
    if not isinstance(response_format, Mapping):
        raise ValueError("response_format must be an object")
    mode = response_format.get("type")
    if mode == "text":
        return None
    if mode == "json_object":
        return CompiledResponseSchemaV3(mode, None, False, _compile({"type": "object"}, False))
    if mode != "json_schema":
        raise ValueError(f"unsupported response_format type: {mode!r}")
    wrapper = response_format.get("json_schema")
    if not isinstance(wrapper, Mapping) or "schema" not in wrapper:
        raise ValueError("json_schema must contain a schema object")
    name = wrapper.get("name")
    strict = wrapper.get("strict", False)
    if (name is not None and not isinstance(name, str)) or type(strict) is not bool:
        raise ValueError("json_schema name must be text and strict must be boolean")
    return CompiledResponseSchemaV3(mode, name, strict, _compile(wrapper["schema"], strict))


def _parse_float(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _reject_constant(text: str) -> Any:
    raise ValueError(f"invalid JSON constant {text!r}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON property {key!r}")
        value[key] = item
    return value


def validate_json_against_schema(
    text: str,
    schema: CompiledResponseSchemaV3,
    *,
    allow_markdown_fence_strip: bool = True,
) -> SchemaValidationVerdict:
    """Parse exactly one finite JSON value and report schema errors by path."""
    fenced = _FENCE.fullmatch(text) if allow_markdown_fence_strip else None
    if fenced is not None:
        text = fenced.group(1)
    try:
        value = json.loads(
            text, parse_float=_parse_float, parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (ValueError, RecursionError) as exc:
        return SchemaValidationVerdict(False, None, (str(exc),), fenced is not None)
    try:
        errors = tuple(_validate(schema.root, value, "$"))
    except RecursionError as exc:
        errors = (str(exc),)
    return SchemaValidationVerdict(not errors, value, errors, fenced is not None)


@dataclass
class _Container:
    kind: str
    phase: str
    rule: _Rule | None
    keys: set[str] = field(default_factory=set)
    key: str | None = None
    count: int = 0


def _accepts_keyword(fn: Any, arg: Any, **kwargs: bool) -> bool:
    try:
        signature(fn).bind(arg, **kwargs)
    except (TypeError, ValueError):
        return False
    return True


def _value_opening(rule: _Rule | None) -> str:
    if rule is None:
        return ""
    if rule.literal_text:
        return rule.literal_text
    # Without a singleton witness, don't guess a branch or an enum choice.
    if rule.enum is not None or rule.const is not None or rule.any_of or rule.one_of:
        return ""
    if rule.types == ("object",):
        if rule.fixed_keys is None:
            return "{"
        return "{" + (rule.fixed_keys[0][1] if rule.fixed_keys else "}")
    if rule.types == ("array",):
        return "[]" if rule.max_items == 0 else "["
    return '"' if rule.types == ("string",) else ""


class ResponseFormatJumpDrafterV3:
    """Track JSON syntax incrementally and offer only deterministic proposals."""

    def __init__(self, tokenizer: Any, schema: CompiledResponseSchemaV3, *, draft_k: int = 7):
        self.tokenizer = tokenizer
        self.schema = schema
        self.draft_k = index(draft_k)
        if self.draft_k < 0:
            raise ValueError("draft_k must be nonnegative")
        self._decode_keyword = _accepts_keyword(tokenizer.decode, [], skip_special_tokens=False)
        self._encode_keyword = _accepts_keyword(tokenizer.encode, "", add_special_tokens=False)
        self._token_context: list[int] = []
        self._context_text = ""
        self._pending_tokens: list[int] = []
        self._chunks: list[str] = []
        self._stack: list[_Container] = []
        self._broken = False
        self._complete = False
        self._draftable = True
        self._in_string = False
        self._escape = False
        self._unicode_left = 0
        self._key_chars: list[str] | None = None
        self._value_chars: list[str] | None = None
        self._scalar_rule: _Rule | None = None
        self._number: list[str] | None = None
        self._number_literal = ""
        self._word = ""
        self._word_pos = 0
        self._hint = ""
        self._hint_pos = 0

    def _decode(self, ids: list[int]) -> str:
        if self._decode_keyword:
            return self.tokenizer.decode(ids, skip_special_tokens=False)
        return self.tokenizer.decode(ids)

    def _flush_tokens(self, *, final: bool = False) -> None:
        if not self._pending_tokens:
            return
        combined = self._token_context + self._pending_tokens
        text = self._decode(combined)
        if text.endswith("�") and len(self._pending_tokens) < 16 and not final:
            return
        if text.startswith(self._context_text):
            delta = text[len(self._context_text):]
        else:
            delta = self._decode(self._pending_tokens)
        # Keep bounded left context for tokenizers that trim leading whitespace.
        self._token_context = combined[-12:]
        self._context_text = text if len(combined) <= 12 else self._decode(self._token_context)
        self._pending_tokens.clear()
        self._observe(delta)

    def observe_content_tokens(self, token_ids: Sequence[int]) -> None:
        """Observe accepted assistant tokens, retaining split UTF-8 until decodable."""
        self._pending_tokens.extend(int(token) for token in token_ids)
        self._flush_tokens()

    def observe_content_text(self, delta: str) -> None:
        """Observe accepted post-thinking assistant content."""
        if delta:
            self._flush_tokens(final=True)
            self._token_context.clear()
            self._context_text = ""
            self._observe(delta)

    def _observe(self, delta: str) -> None:
        if not delta:
            return
        self._chunks.append(delta)
        for char in delta:
            if self._broken:
                break
            if self._hint:
                if char == self._hint[self._hint_pos]:
                    self._hint_pos += 1
                    if self._hint_pos == len(self._hint):
                        self._hint = ""
                else:
                    self._hint = ""
            self._feed(char)

    def _track_hint(self, text: str, first: str) -> None:
        if not self._hint and len(text) > 1 and text[0] == first:
            self._hint = text
            self._hint_pos = 1

    @staticmethod
    def _next_key(frame: _Container) -> str | None:
        """None is ambiguous; the empty string means the closed object is full."""
        rule = frame.rule
        if rule is None or rule.any_of or rule.one_of:
            return None
        if rule.fixed_keys is not None:
            return next((prefix for key, prefix in rule.fixed_keys if key not in frame.keys), "")
        if rule.additional_properties is False and rule.properties.keys() <= frame.keys:
            if all(key in frame.keys for key in rule.required_keys):
                return ""
        return None

    @staticmethod
    def _property_rule(frame: _Container) -> _Rule | None:
        if frame.rule is not None:
            child = frame.rule.properties.get(frame.key, frame.rule.additional_properties)
            if isinstance(child, _Rule):
                return child
        return None

    def _end_value(self) -> None:
        if not self._stack:
            self._complete = True

    def _end_scalar(self, text: str) -> None:
        if self._scalar_rule is not None and self._draftable:
            try:
                value = json.loads(text, parse_float=_parse_float)
                self._draftable = not _validate(self._scalar_rule, value, "$")
            except (ValueError, RecursionError):
                self._draftable = False
        self._scalar_rule = None
        self._end_value()

    def _end_container(self, frame: _Container) -> None:
        rule = frame.rule
        if rule is not None:
            if frame.kind == "object":
                self._draftable = self._draftable and all(key in frame.keys for key in rule.required_keys)
            else:
                self._draftable = self._draftable and frame.count >= rule.min_items
        self._stack.pop()
        self._end_value()

    def _start_value(self, char: str, rule: _Rule | None) -> None:
        literal = rule.literal_text if rule is not None else ""
        self._track_hint(literal, char)
        if char in "{[":
            kind = "object" if char == "{" else "array"
            phase = "key_or_end" if kind == "object" else "value_or_end"
            self._stack.append(_Container(kind, phase, rule))
        elif char == '"':
            kind = "string"
            self._in_string = True
        elif char in _WORDS:
            kind = "null" if char == "n" else "boolean"
            self._word = _WORDS[char]
            self._word_pos = 1
        elif char == "-" or "0" <= char <= "9":
            kind = "number"
            self._number = [char]
            self._number_literal = literal
        else:
            self._broken = True
            return
        if rule is not None and rule.types and kind not in rule.types:
            if kind != "number" or "integer" not in rule.types:
                self._draftable = False
        if rule is not None and kind not in ("object", "array") and (
            rule.enum is not None or rule.const is not None or rule.any_of or rule.one_of
            or (kind == "number" and "integer" in rule.types)
        ):
            self._scalar_rule = rule
            if kind == "string":
                self._value_chars = ['"']

    def _feed_string(self, char: str) -> None:
        if self._key_chars is not None:
            self._key_chars.append(char)
        elif self._value_chars is not None:
            self._value_chars.append(char)
        if self._unicode_left:
            if char not in _HEX:
                self._broken = True
            self._unicode_left -= 1
        elif self._escape:
            self._escape = False
            if char == "u":
                self._unicode_left = 4
            elif char not in '"\\/bfnrt':
                self._broken = True
        elif char == "\\":
            self._escape = True
        elif char == '"':
            self._in_string = False
            if self._key_chars is None:
                if self._value_chars is None:
                    self._end_value()
                else:
                    self._end_scalar("".join(self._value_chars))
                    self._value_chars = None
            else:
                frame = self._stack[-1]
                key = json.loads("".join(self._key_chars))
                self._key_chars = None
                if key in frame.keys or (
                    frame.rule is not None and frame.rule.additional_properties is False
                    and key not in frame.rule.properties
                ):
                    self._draftable = False
                frame.keys.add(key)
                frame.key = key
                frame.phase = "colon"
        elif ord(char) < 32:
            self._broken = True

    def _feed(self, char: str) -> None:
        if self._in_string:
            self._feed_string(char)
            return
        if self._word:
            if char != self._word[self._word_pos]:
                self._broken = True
            else:
                self._word_pos += 1
                if self._word_pos == len(self._word):
                    word, self._word = self._word, ""
                    self._end_scalar(word)
            return
        if self._number is not None:
            if char in _NUMBER_CHARS:
                self._number.append(char)
                return
            number = "".join(self._number)
            if char not in _WS + ",]}" or _NUMBER.fullmatch(number) is None:
                self._broken = True
                return
            self._number = None
            self._number_literal = ""
            self._end_scalar(number)
            # Consume the delimiter again as container syntax.
        if char in _WS:
            return
        if self._complete:
            self._broken = True
            return
        if not self._stack:
            self._start_value(char, self.schema.root)
            return

        frame = self._stack[-1]
        if frame.phase == "after_value":
            if char == ("}" if frame.kind == "object" else "]"):
                self._end_container(frame)
            elif char == ",":
                frame.phase = "key" if frame.kind == "object" else "value"
            else:
                self._broken = True
        elif frame.phase in ("key", "key_or_end"):
            if char == "}" and frame.phase == "key_or_end":
                self._end_container(frame)
            elif char == '"':
                self._track_hint(self._next_key(frame) or "", char)
                self._in_string = True
                self._key_chars = ['"']
            else:
                self._broken = True
        elif frame.phase == "colon":
            if char == ":":
                frame.phase = "value"
            else:
                self._broken = True
        elif char == "]" and frame.phase == "value_or_end":
            self._end_container(frame)
        else:
            frame.phase = "after_value"
            if frame.kind == "array":
                frame.count += 1
                if frame.rule is not None and frame.rule.max_items is not None:
                    if frame.count > frame.rule.max_items:
                        self._draftable = False
                child = frame.rule.items if frame.rule is not None else None
            else:
                child = self._property_rule(frame)
            self._start_value(char, child)

    def _known_number(self) -> bool:
        return (
            self._number is not None and len(self._number) == len(self._number_literal)
            and "".join(self._number) == self._number_literal
        )

    def _after_value_hint(self, frame: _Container) -> str:
        if frame.kind == "object":
            key = self._next_key(frame)
            return "" if key is None else ("," + key if key else "}")
        rule = frame.rule
        if rule is None:
            return ""
        if frame.count == rule.max_items:
            return "]"
        return "," if frame.count < rule.min_items else ""

    def _forced_text(self) -> str:
        if self._hint:
            rest = self._hint[self._hint_pos:]
            if self._in_string and self._key_chars is None and self._hint[0] == '"' and self._stack:
                rest += self._after_value_hint(self._stack[-1])
            return rest
        if self._in_string:
            return ""
        if self._word:
            if self._scalar_rule is not None and _validate(self._scalar_rule, json.loads(self._word), "$"):
                return ""
            return self._word[self._word_pos:]
        if self._number is not None and not self._known_number():
            return ""
        if not self._stack:
            return _value_opening(self.schema.root) if self._number is None else ""

        frame = self._stack[-1]
        if frame.phase == "after_value":
            return self._after_value_hint(frame)
        if frame.kind == "object":
            if frame.phase == "colon":
                return ":"
            if frame.phase == "value":
                return _value_opening(self._property_rule(frame))
            key = self._next_key(frame)
            return "}" if key == "" and frame.phase == "key_or_end" else key or ""

        rule = frame.rule
        if rule is not None:
            if frame.phase == "value_or_end" and rule.max_items == 0:
                return "]"
            if frame.phase == "value" or frame.count < rule.min_items:
                return _value_opening(rule.items)
        return ""

    def propose_jump_forward(self) -> tuple[int, ...]:
        """Return up to draft_k tokens; callers must still verify draft tokens."""
        if not self.draft_k or self._pending_tokens or self._broken or self._complete or not self._draftable:
            return ()
        text = self._forced_text()
        if not text:
            return ()
        encoded = (
            self.tokenizer.encode(text, add_special_tokens=False) if self._encode_keyword
            else self.tokenizer.encode(text)
        )
        ids = [int(token) for token in getattr(encoded, "ids", encoded)]
        # Some tokenizers add or normalize whitespace at the join. Never draft
        # a sequence whose decoded continuation differs from the forced text.
        if self._decode(self._token_context + ids) != self._context_text + text:
            return ()
        return tuple(ids[:self.draft_k])

    def is_complete_root_json(self) -> bool:
        """Recognize a closed root; an unconstrained number needs a delimiter."""
        if self._broken or self._stack or self._pending_tokens:
            return False
        return self._complete or self._known_number()

    def finalize_and_validate(self) -> SchemaValidationVerdict:
        """Validate the entire accepted content, including any trailing bytes."""
        self._flush_tokens(final=True)
        return validate_json_against_schema("".join(self._chunks), self.schema)
