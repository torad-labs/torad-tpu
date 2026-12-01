"""Native Inkling 2 Small chat template renderer & streaming reasoning/text/tool parser.

Matches `/home/marcos/.local/share/rig/heads/inkling-2-small/assets/chat-template.jinja` 1:1
for OpenAI `/v1/chat/completions` (used by Splice `dialect = "openai-chat"`) and Anthropic
`/v1/messages`:
  - Special tokens:
      `<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`,
      `<|content_text|>`, `<|content_thinking|>`, `<|content_xml|>`,
      `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`
  - Supports `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or float).
  - Parses Inkling 2's generated output incrementally into:
      * `reasoning_content` (`<|content_thinking|>...<|end_message|>`)
      * `content` (`<|content_text|>...<|end_message|>`)
      * `tool_calls` (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`)
  - Stops immediately on `<|content_model_end_sampling|>` or `<|endoftext|>`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import uuid
from typing import Any, Sequence

INKLING2_EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

INKLING2_ROLE_TOKEN: dict[str, str] = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "developer": "<|message_system|>",
    "tool": "<|message_tool|>",
}

MSG_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

STOP_CONTROL_STRINGS: tuple[str, ...] = (END_SAMPLING, ENDOFTEXT)
# Longest Inkling 2 control token is `<|content_model_end_sampling|>` (30 chars, no whitespace).
# Bounding the partial-tag holdback prevents a literal `<|` in prose/code from stalling the stream.
MAX_CONTROL_TAG_LEN: int = 36


def _tojson_compact(obj: Any, *, sort_keys: bool = True) -> str:
    return json.dumps(obj, sort_keys=sort_keys, separators=(",", ":"), ensure_ascii=False)


def _format_thinking_effort(reasoning_effort: Any) -> str:
    eff = 0.9 if reasoning_effort is None else reasoning_effort
    if isinstance(eff, str):
        key = eff.strip().lower()
        num = INKLING2_EFFORT_MAP.get(key, 0.9)
    else:
        num = float(eff)
    num = max(0.0, min(0.99, num))
    val_str = "0" if num == 0.0 else f"{num:g}"
    return f"<|message_system|><|content_text|>Thinking effort level: {val_str}<|end_message|>"


def render_inkling2_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: Any = None,
) -> str:
    """Render OpenAI/Splice chat messages into exact Inkling 2 Small prompt format."""
    out: list[str] = []

    if tools:
        specs = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            specs.append(
                {
                    "description": fn.get("description") or "",
                    "name": fn.get("name", ""),
                    "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                    "type": tool.get("type") or "function",
                }
            )
        if specs:
            out.append("<|message_system|>tool_declare<|content_xml|>")
            out.append(_tojson_compact(specs, sort_keys=True))
            out.append("<|end_message|>")

    # Index tool_call_id -> tool name for tool messages
    tc_id_to_name: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    effort_emitted = False
    for msg in messages:
        raw_role = str(msg.get("role", "user"))
        role = "system" if raw_role == "developer" else raw_role
        if role not in INKLING2_ROLE_TOKEN:
            role = "user"

        if not effort_emitted and role != "system":
            out.append(_format_thinking_effort(reasoning_effort))
            effort_emitted = True

        rtok = INKLING2_ROLE_TOKEN[role]
        if role == "tool":
            tname = msg.get("name") or tc_id_to_name.get(str(msg.get("tool_call_id", "")), "")
            if tname:
                rtok = rtok + str(tname)
        elif role == "assistant" and msg.get("name"):
            rtok = rtok + str(msg["name"])

        rc = msg.get("reasoning_content")
        if role == "assistant" and rc:
            out.append(f"{rtok}<|content_thinking|>{rc}<|end_message|>")

        content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []
        if isinstance(content, str):
            if content or not (role == "assistant" and (tool_calls or rc)):
                out.append(f"{rtok}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    out.append(f"{rtok}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text"):
                        out.append(f"{rtok}<|content_text|>{part.get('text', '')}<|end_message|>")
                    elif ptype in ("image", "input_image", "image_url"):
                        out.append(f"{rtok}<|content_image|><|unused_200054|><|end_message|>")

        if role == "assistant" and tool_calls:
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fname = str(fn.get("name", ""))
                raw_args = fn.get("arguments", fn.get("input", {}))
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                args_inner = ",".join(
                    f"{json.dumps(k, ensure_ascii=False)}:{_tojson_compact(v, sort_keys=False)}"
                    for k, v in sorted(args.items())
                )
                out.append(
                    f"<|message_model|>{fname}<|content_invoke_tool_json|>"
                    f'{{"name":{json.dumps(fname, ensure_ascii=False)},"args":{{{args_inner}}}}}<|end_message|>'
                )

        if role == "assistant":
            out.append(END_SAMPLING)

    if not effort_emitted:
        out.append(_format_thinking_effort(reasoning_effort))

    return "".join(out)


@dataclass
class ParsedDelta:
    reasoning_delta: str = ""
    content_delta: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False


class Inkling2StreamParser:
    """Incremental parser turning Inkling 2 raw decoded pieces into OpenAI reasoning/content/tool deltas."""

    def __init__(self) -> None:
        self._buf: str = ""
        self._mode: str = "idle"  # "idle" | "header" | "thinking" | "text" | "tool"
        self._tool_name_hint: str = ""
        self._tool_buf: str = ""
        self._tool_index: int = 0
        self._cur_tool_id: str = ""
        self._cur_tool_started: bool = False
        self._cur_tool_args_start: int = -1
        self._cur_tool_args_pos: int = 0
        self._cur_tool_args_depth: int = 0
        self._cur_tool_args_in_str: bool = False
        self._cur_tool_args_esc: bool = False
        self._cur_tool_args_done: bool = False
        self.stopped: bool = False
        self.full_reasoning: list[str] = []
        self.full_content: list[str] = []
        self.all_tool_calls: list[dict[str, Any]] = []

    def _reset_cur_tool(self) -> None:
        self._cur_tool_id = ""
        self._cur_tool_started = False
        self._cur_tool_args_start = -1
        self._cur_tool_args_pos = 0
        self._cur_tool_args_depth = 0
        self._cur_tool_args_in_str = False
        self._cur_tool_args_esc = False
        self._cur_tool_args_done = False

    def _extract_tool_name_so_far(self) -> str:
        name = self._tool_name_hint.strip()
        if name:
            return name
        buf = self._tool_buf
        # Scan top-level JSON object for `"name": "..."` without breaking on nested keys.
        depth = 0
        in_str = False
        esc = False
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == "{":
                depth += 1
                i += 1
                continue
            if ch == "}":
                depth -= 1
                i += 1
                continue
            if ch == '"':
                if depth == 1 and buf.startswith('"name"', i):
                    j = i + 6
                    while j < n and buf[j].isspace():
                        j += 1
                    if j < n and buf[j] == ":":
                        j += 1
                        while j < n and buf[j].isspace():
                            j += 1
                        if j < n and buf[j] == '"':
                            k = j + 1
                            e2 = False
                            while k < n:
                                c2 = buf[k]
                                if e2:
                                    e2 = False
                                elif c2 == "\\":
                                    e2 = True
                                elif c2 == '"':
                                    try:
                                        val = json.loads(buf[j : k + 1])
                                        if isinstance(val, str) and val.strip():
                                            return val.strip()
                                    except json.JSONDecodeError:
                                        pass
                                    break
                                k += 1
                in_str = True
                i += 1
                continue
            i += 1
        return ""

    def _find_top_level_args_obj_start(self) -> int:
        buf = self._tool_buf
        depth = 0
        in_str = False
        esc = False
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == "{":
                depth += 1
                i += 1
                continue
            if ch == "}":
                depth -= 1
                i += 1
                continue
            if ch == '"':
                if depth == 1:
                    for key in ('"args"', '"arguments"', '"input"'):
                        if buf.startswith(key, i):
                            j = i + len(key)
                            while j < n and buf[j].isspace():
                                j += 1
                            if j < n and buf[j] == ":":
                                j += 1
                                while j < n and buf[j].isspace():
                                    j += 1
                                if j < n:
                                    return j if buf[j] == "{" else -2
                in_str = True
                i += 1
                continue
            i += 1
        return -1

    def _stream_tool_progress(self, delta: ParsedDelta) -> None:
        if self._cur_tool_args_done:
            return
        name = self._extract_tool_name_so_far()
        if not name:
            return
        if self._cur_tool_args_start == -1:
            pos = self._find_top_level_args_obj_start()
            if pos < 0:
                return
            self._cur_tool_args_start = pos
            self._cur_tool_args_pos = pos
            self._cur_tool_args_depth = 0
            self._cur_tool_args_in_str = False
            self._cur_tool_args_esc = False

        if not self._cur_tool_id:
            self._cur_tool_id = f"call_{uuid.uuid4().hex[:12]}"
        if not self._cur_tool_started:
            self._cur_tool_started = True
            delta.tool_call_deltas.append(
                {
                    "index": self._tool_index,
                    "id": self._cur_tool_id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }
            )

        buf = self._tool_buf
        start = self._cur_tool_args_pos
        i = start
        n = len(buf)
        while i < n:
            ch = buf[i]
            if self._cur_tool_args_in_str:
                if self._cur_tool_args_esc:
                    self._cur_tool_args_esc = False
                elif ch == "\\":
                    self._cur_tool_args_esc = True
                elif ch == '"':
                    self._cur_tool_args_in_str = False
                i += 1
                continue
            if ch == '"':
                self._cur_tool_args_in_str = True
                i += 1
                continue
            if ch == "{":
                self._cur_tool_args_depth += 1
                i += 1
                continue
            if ch == "}":
                self._cur_tool_args_depth -= 1
                i += 1
                if self._cur_tool_args_depth == 0:
                    self._cur_tool_args_done = True
                    break
                continue
            i += 1

        if i > start:
            piece = buf[start:i]
            self._cur_tool_args_pos = i
            delta.tool_call_deltas.append(
                {
                    "index": self._tool_index,
                    "function": {"arguments": piece},
                }
            )

    def _emit_tool(self, raw_json: str, delta: ParsedDelta) -> None:
        raw_s = raw_json.strip()
        name = self._tool_name_hint.strip()
        args: Any = {}
        try:
            obj = json.loads(raw_s)
            if isinstance(obj, dict):
                if obj.get("name"):
                    name = str(obj["name"])
                if "args" in obj:
                    args = obj["args"]
                elif "arguments" in obj:
                    args = obj["arguments"]
                elif "input" in obj:
                    args = obj["input"]
        except json.JSONDecodeError:
            args = {"raw": raw_s}
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        cid = self._cur_tool_id or f"call_{uuid.uuid4().hex[:12]}"
        tc = {
            "index": self._tool_index,
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
        was_streamed = self._cur_tool_started
        self._tool_index += 1
        self._reset_cur_tool()
        self.all_tool_calls.append(tc)
        delta.tool_calls.append(tc)
        if not was_streamed:
            delta.tool_call_deltas.append(tc)

    def feed(self, piece: str) -> ParsedDelta:
        delta = ParsedDelta()
        if self.stopped or not piece:
            delta.stopped = self.stopped
            return delta
        self._buf += piece

        while self._buf and not self.stopped:
            # Check for stop markers first
            stop_pos = -1
            for sm in STOP_CONTROL_STRINGS:
                idx = self._buf.find(sm)
                if idx != -1 and (stop_pos == -1 or idx < stop_pos):
                    stop_pos = idx
            if stop_pos != -1:
                before = self._buf[:stop_pos]
                self._buf = ""
                if before:
                    sub = self._consume_text(before)
                    delta.reasoning_delta += sub.reasoning_delta
                    delta.content_delta += sub.content_delta
                    delta.tool_calls.extend(sub.tool_calls)
                    delta.tool_call_deltas.extend(sub.tool_call_deltas)
                self.stopped = True
                delta.stopped = True
                return delta

            # Hold back any trailing partial `<|...` control tag (or single trailing `<`) until complete,
            # bounded by MAX_CONTROL_TAG_LEN and no whitespace so literal `<|` in prose/code never stalls!
            lt = self._buf.rfind("<|")
            tail = self._buf[lt:] if lt != -1 else ""
            if (
                lt != -1
                and "|>" not in tail
                and len(tail) < MAX_CONTROL_TAG_LEN
                and not any(ch.isspace() for ch in tail)
            ):
                ready = self._buf[:lt]
                self._buf = tail
                if not ready:
                    break
            elif self._buf.endswith("<"):
                ready = self._buf[:-1]
                self._buf = "<"
                if not ready:
                    break
            else:
                ready = self._buf
                self._buf = ""

            sub = self._consume_text(ready)
            delta.reasoning_delta += sub.reasoning_delta
            delta.content_delta += sub.content_delta
            delta.tool_calls.extend(sub.tool_calls)
            delta.tool_call_deltas.extend(sub.tool_call_deltas)
            if self._buf:
                break

        return delta

    def _consume_text(self, text: str) -> ParsedDelta:
        delta = ParsedDelta()
        pos = 0
        n = len(text)
        while pos < n:
            if self._mode in ("idle", "header"):
                # Look for <|content_thinking|>, <|content_text|>, or <|content_invoke_tool_json|>
                i_th = text.find(CONTENT_THINKING, pos)
                i_tx = text.find(CONTENT_TEXT, pos)
                i_tl = text.find(CONTENT_TOOL_JSON, pos)
                cands = [(i, m) for i, m in ((i_th, "thinking"), (i_tx, "text"), (i_tl, "tool")) if i != -1]
                if not cands:
                    rem = text[pos:]
                    if MSG_MODEL in rem:
                        self._mode = "header"
                        self._tool_name_hint = rem.split(MSG_MODEL)[-1]
                    elif self._mode == "header":
                        self._tool_name_hint += rem
                    elif rem.strip() and not rem.startswith("<|"):
                        # Fallback only if model never emitted <|message_model|>
                        self._mode = "text"
                        delta.content_delta += rem
                        self.full_content.append(rem)
                    break
                idx, next_mode = min(cands, key=lambda x: x[0])
                hdr = text[pos:idx]
                if MSG_MODEL in hdr:
                    self._tool_name_hint = hdr.split(MSG_MODEL)[-1]
                elif hdr:
                    self._tool_name_hint += hdr
                tag_len = len(
                    CONTENT_THINKING if next_mode == "thinking"
                    else CONTENT_TEXT if next_mode == "text"
                    else CONTENT_TOOL_JSON
                )
                self._mode = next_mode
                if next_mode == "tool":
                    self._tool_buf = ""
                    self._reset_cur_tool()
                pos = idx + tag_len
            else:
                end_i = text.find(END_MESSAGE, pos)
                chunk = text[pos:end_i] if end_i != -1 else text[pos:]
                if self._mode == "thinking":
                    if chunk:
                        delta.reasoning_delta += chunk
                        self.full_reasoning.append(chunk)
                elif self._mode == "text":
                    if chunk:
                        delta.content_delta += chunk
                        self.full_content.append(chunk)
                elif self._mode == "tool":
                    if chunk:
                        self._tool_buf += chunk
                        self._stream_tool_progress(delta)
                if end_i != -1:
                    if self._mode == "tool":
                        self._emit_tool(self._tool_buf, delta)
                        self._tool_buf = ""
                    self._tool_name_hint = ""
                    self._mode = "idle"
                    pos = end_i + len(END_MESSAGE)
                else:
                    break
        return delta

    def flush(self) -> ParsedDelta:
        delta = ParsedDelta(stopped=self.stopped)
        if self._buf:
            rem = self._buf
            self._buf = ""
            sub = self._consume_text(rem)
            delta.reasoning_delta += sub.reasoning_delta
            delta.content_delta += sub.content_delta
            delta.tool_calls.extend(sub.tool_calls)
            delta.tool_call_deltas.extend(sub.tool_call_deltas)
        if self._mode == "tool" and self._tool_buf.strip():
            self._emit_tool(self._tool_buf, delta)
            self._tool_buf = ""
            self._mode = "idle"
        return delta
