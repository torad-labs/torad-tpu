"""Speculative tool-call grammar hints; the target model still verifies each draft."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from models.inkling2_small.serving.chat_format import MSG_MODEL, CONTENT_TOOL_JSON, END_MESSAGE
from models.inkling2_small.serving.prompt_lookup_drafter import PLDProposal


@dataclass(frozen=True)
class CompiledToolSchemaV3:
    name: str
    required_keys: tuple[str, ...]
    property_types: dict[str, tuple[str, ...]]
    enum_values: dict[str, tuple[Any, ...]]
    additional_properties: bool
    envelope_prefix: str
    deterministic_first_key_prefix: str


def _envelope_prefix(name: str) -> str:
    return '{"name":' + json.dumps(name) + ',"args":{'


def compile_tool_schemas(
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    strict_sorted_required_hint: bool = True,
) -> dict[str, CompiledToolSchemaV3]:
    """Extract just the top-level constraints and the speculative first-key hint."""
    schemas: dict[str, CompiledToolSchemaV3] = {}
    for tool in tools or ():
        if tool.get("type") == "function":
            definition = tool.get("function")
            schema_key = "parameters"
        else:
            definition = tool
            schema_key = "input_schema"
        if not isinstance(definition, Mapping):
            continue
        name = definition.get("name")
        if not isinstance(name, str) or not name:
            continue
        spec = definition.get(schema_key)
        if not isinstance(spec, Mapping):
            spec = {}

        required = tuple(spec.get("required") or ())
        additional = spec.get("additionalProperties") is not False
        property_types: dict[str, tuple[str, ...]] = {}
        enum_values: dict[str, tuple[Any, ...]] = {}
        for key, rule in (spec.get("properties") or {}).items():
            if not isinstance(rule, Mapping):
                rule = {}
            types = rule.get("type")
            if isinstance(types, str):
                property_types[key] = (types,)
            else:
                property_types[key] = tuple(types or ())
            if "enum" in rule:
                enum_values[key] = tuple(rule["enum"])

        envelope = _envelope_prefix(name)
        prefix = envelope
        first_key = None
        if len(property_types) == 1 and (not additional or len(required) == 1):
            first_key = next(iter(property_types))
        elif strict_sorted_required_hint and not additional and required:
            if set(required) == set(property_types):
                first_key = min(required)
        if first_key is not None:
            prefix += json.dumps(first_key) + ":"
            values = enum_values.get(first_key, ())
            if len(values) == 1:
                prefix += json.dumps(values[0])

        schemas[name] = CompiledToolSchemaV3(
            name, required, property_types, enum_values, additional, envelope, prefix,
        )
    return schemas


_JSON_WS = " \t\r\n"
_HEX = "0123456789abcdefABCDEF"
_SCALAR = re.compile(r"(?:null|true|false|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_JSON_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _enum_equal(value: Any, choice: Any) -> bool:
    # JSON numbers compare by value, but booleans are not numbers, even nested.
    if isinstance(value, bool) or isinstance(choice, bool):
        return value is choice
    if isinstance(value, dict) and isinstance(choice, dict):
        return value.keys() == choice.keys() and all(
            _enum_equal(item, choice[key]) for key, item in value.items()
        )
    if isinstance(value, list) and isinstance(choice, list):
        return len(value) == len(choice) and all(
            _enum_equal(a, b) for a, b in zip(value, choice)
        )
    return value == choice


class IncrementalJSONToolFSMV3:
    """Track one outer JSON object in amortized constant time per character."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.in_string = False
        self.escape = False
        self.stack: list[str] = []
        self.seen_arg_keys: list[str] = []
        self.current_key: str | None = None
        self.is_complete_json = False
        self.syntax_error: str | None = None
        self._raw_chunks: list[str] = []
        self._states: list[str] = []
        self._key_chars: list[str] | None = None
        self._root_key: str | None = None
        self._in_args = False
        self._unicode_left = 0
        self._scalar: list[str] = []

    @property
    def depth(self) -> int:
        return len(self.stack)

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_chunks)

    def _fail(self, reason: str) -> None:
        self.syntax_error = reason
        self.is_complete_json = False

    def _open(self, char: str) -> None:
        if self.depth == 1 and self._root_key == "args" and char == "{":
            self._in_args = True
        self.stack.append(char)
        self._states.append("key or end" if char == "{" else "value or end")

    def _close(self) -> None:
        if self.depth == 2:
            self._in_args = False
        self.stack.pop()
        self._states.pop()
        self.is_complete_json = not self.stack

    def _feed_string(self, char: str) -> None:
        if self._key_chars is not None:
            self._key_chars.append(char)
        if self._unicode_left:
            if char not in _HEX:
                self._fail("invalid Unicode escape")
            self._unicode_left -= 1
        elif self.escape:
            self.escape = False
            if char == "u":
                self._unicode_left = 4
            elif char not in '"\\/bfnrt':
                self._fail("invalid string escape")
        elif char == "\\":
            self.escape = True
        elif char == '"':
            self.in_string = False
            if self._key_chars is not None:
                key = json.loads("".join(self._key_chars))
                self._key_chars = None
                if self.depth == 1:
                    self._root_key = key
                else:
                    self.current_key = key
                    self.seen_arg_keys.append(key)
        elif ord(char) < 32:
            self._fail("unescaped control character in string")

    def _feed_char(self, char: str) -> None:
        if self.in_string:
            self._feed_string(char)
            return
        if self._scalar:
            if char not in _JSON_WS + ",]}":
                self._scalar.append(char)
                return
            scalar = "".join(self._scalar)
            self._scalar.clear()
            if _SCALAR.fullmatch(scalar) is None:
                self._fail("invalid JSON number or literal")
                return
            # The same character also delimits the preceding value.
        if char in _JSON_WS:
            return
        if not self.stack:
            if self.is_complete_json:
                self._fail("trailing data after outer object")
            elif char == "{":
                self._open(char)
            else:
                self._fail("expected an outer object")
            return

        state = self._states[-1]
        if state == "after value":
            in_object = self.stack[-1] == "{"
            if char == ("}" if in_object else "]"):
                self._close()
            elif char == ",":
                self._states[-1] = "key" if in_object else "value"
            else:
                self._fail("expected comma or container close")
        elif state == "key" or state == "key or end":
            if char == "}" and state == "key or end":
                self._close()
            elif char == '"':
                self._states[-1] = "colon"
                self.in_string = True
                if self.depth == 1 or (self.depth == 2 and self._in_args):
                    self._key_chars = ['"']
            else:
                self._fail("expected object key")
        elif state == "colon":
            if char == ":":
                self._states[-1] = "value"
            else:
                self._fail("expected colon after object key")
        elif char == "]" and state == "value or end":
            self._close()
        else:
            self._states[-1] = "after value"
            if char == '"':
                self.in_string = True
            elif char in "{[":
                self._open(char)
            elif char in "-0123456789ntf":
                self._scalar.append(char)
            else:
                self._fail("expected JSON value")

    def feed(self, text: str) -> None:
        if not text:
            return
        self._raw_chunks.append(text)
        for char in text:
            if self.syntax_error is not None:
                break
            self._feed_char(char)

    def validate_completed(
        self, schema: CompiledToolSchemaV3 | None = None,
    ) -> tuple[bool, list[str]]:
        if not self.is_complete_json:
            return False, [self.syntax_error or "incomplete JSON object"]
        try:
            body = json.loads(self.raw_text)
        except (ValueError, RecursionError) as exc:
            return False, [str(exc)]

        name, args = body.get("name"), body.get("args")
        errors: list[str] = []
        if not isinstance(name, str):
            errors.append("expected string 'name'")
        if not isinstance(args, dict):
            errors.append("expected object 'args'")
        if errors or schema is None:
            return not errors, errors

        if name != schema.name:
            errors.append(f"expected tool name {schema.name!r}, got {name!r}")
        for key in schema.required_keys:
            if key not in args:
                errors.append(f"missing required argument {key!r}")
        for key, value in args.items():
            if not schema.additional_properties and key not in schema.property_types:
                errors.append(f"unknown argument {key!r}")
                continue
            types = schema.property_types.get(key, ())
            if types and not any(type(value) in _JSON_TYPES.get(kind, ()) for kind in types):
                errors.append(f"argument {key!r} must have type {' or '.join(types)}")
            choices = schema.enum_values.get(key)
            if choices is not None and not any(_enum_equal(value, choice) for choice in choices):
                errors.append(f"argument {key!r} is not in its enum")
        return not errors, errors


def _find_marker(text: str, pos: int, markers: tuple[str, ...]) -> tuple[int, str | None]:
    """Find the next delimiter, or hold back a suffix that may finish next chunk."""
    end = len(text)
    found = None
    for marker in markers:
        index = text.find(marker, pos)
        if 0 <= index < end:
            end, found = index, marker
    if found is not None:
        return end, found
    held = 0
    for marker in markers:
        for length in range(min(len(marker) - 1, end - pos), held, -1):
            if text.endswith(marker[:length]):
                held = length
                break
    return end - held, None


class ToolJumpForwardDrafterV3:
    """Draft JSON and end markers from the stream of verified model tokens."""

    def __init__(
        self,
        tokenizer: Any,
        tools: Sequence[Mapping[str, Any]] | None = None,
        *,
        draft_k: int = 7,
        strict_sorted_required_hint: bool = True,
        msg_start_marker: str = MSG_MODEL,
        tool_json_marker: str = CONTENT_TOOL_JSON,
        msg_end_marker: str = END_MESSAGE,
    ) -> None:
        self.tokenizer = tokenizer
        self.draft_k = draft_k
        self.msg_start_marker = msg_start_marker
        self.tool_json_marker = tool_json_marker
        self.msg_end_marker = msg_end_marker
        self._start_markers = (msg_start_marker,)
        self._header_markers = (msg_start_marker, tool_json_marker, msg_end_marker)
        self._end_markers = (msg_end_marker,)
        if not all(self._header_markers) or len(set(self._header_markers)) != 3:
            raise ValueError("tool message markers must be nonempty and distinct")
        self.compiled_schemas = compile_tool_schemas(
            tools, strict_sorted_required_hint=strict_sorted_required_hint,
        )
        get_vocab = getattr(tokenizer, "get_vocab", None)
        self.end_msg_token_id = get_vocab().get(msg_end_marker) if get_vocab else None
        try:
            inspect.signature(tokenizer.decode).bind([], skip_special_tokens=False)
        except (ValueError, TypeError):
            self._preserve_special_tokens = False
        else:
            self._preserve_special_tokens = True

        self.fsm = IncrementalJSONToolFSMV3()
        self.reset()

    def reset(self) -> None:
        self.fsm.reset()
        self.active_tool_name: str | None = None
        self._target_prefix = ""
        self._matched = 0
        self._pending = ""
        self._name_chunks: list[str] | None = None
        self._stats = {
            "tool_invocations_seen": 0,
            "jump_forward_proposals": 0,
            "jump_forward_tokens_proposed": 0,
            "schema_validations_ok": 0,
            "schema_validations_failed": 0,
        }

    @property
    def remaining_prefix(self) -> str:
        return self._target_prefix[self._matched:]

    def _begin_tool(self, name: str) -> None:
        schema = self.compiled_schemas.get(name)
        self.active_tool_name = name
        self.fsm.reset()
        self._target_prefix = (
            schema.deterministic_first_key_prefix if schema is not None else _envelope_prefix(name)
        )
        self._matched = 0
        self._stats["tool_invocations_seen"] += 1

    def _feed_body(self, text: str) -> None:
        self.fsm.feed(text)
        length = min(len(text), len(self._target_prefix) - self._matched)
        if length:
            if self._target_prefix.startswith(text[:length], self._matched):
                self._matched += length
            else:
                self._target_prefix = ""
                self._matched = 0

    def _end_tool(self) -> None:
        schema = self.compiled_schemas.get(self.active_tool_name)
        if schema is not None:
            ok, _ = self.fsm.validate_completed(schema)
            self._stats["schema_validations_ok" if ok else "schema_validations_failed"] += 1
        self.active_tool_name = None
        self._target_prefix = ""
        self._matched = 0

    def observe_accepted_tokens(self, token_ids: Sequence[int]) -> None:
        if len(token_ids) == 0:
            return
        ids = list(token_ids)
        if self._preserve_special_tokens:
            decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        else:
            decoded = self.tokenizer.decode(ids)
        text = self._pending + decoded
        self._pending = ""
        pos = 0
        while pos < len(text):
            if self.active_tool_name is not None:
                end, marker = _find_marker(text, pos, self._end_markers)
                self._feed_body(text[pos:end])
                if marker is not None:
                    self._end_tool()
            elif self._name_chunks is not None:
                end, marker = _find_marker(text, pos, self._header_markers)
                if marker == self.msg_start_marker:
                    self._name_chunks = []
                elif marker == self.msg_end_marker:
                    self._name_chunks = None
                else:
                    self._name_chunks.append(text[pos:end])
                    if marker == self.tool_json_marker:
                        name = "".join(self._name_chunks)
                        self._name_chunks = None
                        if name:
                            self._begin_tool(name)
            else:
                end, marker = _find_marker(text, pos, self._start_markers)
                if marker is not None:
                    self._name_chunks = []

            if marker is None:
                self._pending = text[end:]
                break
            pos = end + len(marker)

    def propose_jump_forward(self, draft_k: int | None = None) -> PLDProposal:
        k = draft_k or self.draft_k
        ids: tuple[int, ...] = ()
        if k > 0 and self.active_tool_name is not None and not self._pending:
            if self.fsm.is_complete_json:
                if self.end_msg_token_id is not None:
                    ids = (int(self.end_msg_token_id),)
            elif self.fsm.syntax_error is None and self._matched < len(self._target_prefix):
                encoded = self.tokenizer.encode(self.remaining_prefix, add_special_tokens=False)
                tokens = getattr(encoded, "ids", encoded)
                ids = tuple(int(token) for token in tokens[:k])
        valid_len = len(ids)
        if valid_len:
            self._stats["jump_forward_proposals"] += 1
            self._stats["jump_forward_tokens_proposed"] += valid_len
        return PLDProposal(ids + (0,) * (k - valid_len), 99 if valid_len else 0, valid_len)

    def stats(self) -> dict[str, Any]:
        return dict(self._stats)


def blend_grammar_pld_dspark_batch(
    grammar_proposals: Sequence[PLDProposal],
    pld_proposals: Sequence[PLDProposal],
    dspark_drafts: np.ndarray,
    dspark_q: np.ndarray,
    *,
    min_pld_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlay grammar (2) and PLD (1) point masses onto DSpark drafts (0)."""
    drafts = np.array(dspark_drafts, dtype=np.int64, copy=True)
    q = np.array(dspark_q, dtype=np.float32, copy=True)
    if drafts.ndim != 2 or q.shape != drafts.shape:
        raise ValueError(f"dspark_drafts {drafts.shape} and dspark_q {q.shape} must both be (B, K)")
    batch, width = drafts.shape
    if len(grammar_proposals) != batch or len(pld_proposals) != batch:
        raise ValueError(f"expected {batch} grammar and PLD proposals")

    sources = np.zeros(drafts.shape, dtype=np.uint8)
    for row, (grammar, pld) in enumerate(zip(grammar_proposals, pld_proposals)):
        grammar_len = min(max(0, grammar.valid_len), width)
        if grammar_len:
            drafts[row, :grammar_len] = grammar.tokens[:grammar_len]
            q[row, :grammar_len] = 1.0
            sources[row, :grammar_len] = 2
        pld_len = min(pld.valid_len, width)
        if pld.matched_order >= min_pld_order and pld_len > grammar_len:
            drafts[row, grammar_len:pld_len] = pld.tokens[grammar_len:pld_len]
            q[row, grammar_len:pld_len] = 1.0
            sources[row, grammar_len:pld_len] = 1
    return drafts, q, sources
