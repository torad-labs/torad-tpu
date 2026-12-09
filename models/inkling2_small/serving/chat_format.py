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

from collections.abc import Mapping
from dataclasses import dataclass, field
import base64
import hashlib
import http.client
import ipaddress
import json
import math
import os
import socket
import ssl
import urllib.error
from urllib.parse import urljoin, urlparse
import urllib.request
import uuid
from typing import Any, Callable, Optional, Sequence, Tuple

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
CONTENT_IMAGE = "<|content_image|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

_IMAGE_PART_TYPES: frozenset[str] = frozenset(
    {"image", "input_image", "image_url", "image_bytes", "encoded_image"}
)
_MAX_REMOTE_IMAGE_BYTES: int = 32 * 1024 * 1024

STOP_CONTROL_STRINGS: tuple[str, ...] = (END_SAMPLING, ENDOFTEXT)
# Longest Inkling 2 control token is `<|content_model_end_sampling|>` (30 chars, no whitespace).
# Bounding the partial-tag holdback prevents a literal `<|` in prose/code from stalling the stream.
MAX_CONTROL_TAG_LEN: int = 36


def _tojson_compact(obj: Any, *, sort_keys: bool = True) -> str:
    return json.dumps(obj, sort_keys=sort_keys, separators=(",", ":"), ensure_ascii=False)


def coerce_effort_value(val: Any, *, strict_named: bool = False) -> Any:
    """Normalize named (`none..max`, `ultracode -> max`) or numeric (`[0.0, 1.0]`) effort values."""
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError("effort must be a string or number, not boolean")
    if isinstance(val, (int, float)):
        num = float(val)
        if not math.isfinite(num) or num < 0.0 or num > 1.0:
            raise ValueError("numeric effort must be finite in [0.0, 1.0]")
        return max(0.0, min(0.99, num))
    if isinstance(val, str):
        s = val.strip().lower()
        if not s:
            if strict_named:
                raise ValueError("reasoning effort cannot be empty")
            return None
        if s == "ultracode":
            return "max"
        if s in INKLING2_EFFORT_MAP:
            return s
        parsed_num = False
        try:
            num = float(s)
            parsed_num = True
        except ValueError:
            num = math.nan
        if parsed_num:
            if not math.isfinite(num) or num < 0.0 or num > 1.0:
                raise ValueError("numeric effort must be finite in [0.0, 1.0]")
            return max(0.0, min(0.99, num))
        if strict_named:
            raise ValueError("unsupported reasoning effort")
        return s
    raise ValueError("effort must be a string or number")


def resolve_thinking_effort_from_obj(
    thinking: Any,
    *,
    strict_named: bool = False,
) -> Any:
    """Resolve effort from an Anthropic/OpenAI `thinking` object (`disabled`, `effort`, or `budget_tokens`)."""
    if thinking is None:
        return None
    if not isinstance(thinking, Mapping):
        raise ValueError("thinking must be an object")
    raw_type = thinking.get("type")
    ttype = raw_type.strip().lower() if isinstance(raw_type, str) else ""
    if ttype == "disabled":
        return "none"
    if thinking.get("effort") is not None:
        return coerce_effort_value(thinking["effort"], strict_named=strict_named)
    if ttype in ("enabled", "adaptive"):
        raw_budget = thinking.get("budget_tokens")
        if isinstance(raw_budget, bool):
            raise ValueError("budget_tokens must be an integer")
        budget = int(raw_budget or 0)
        if budget <= 0:
            return "high"
        if budget <= 2048:
            return "low"
        if budget <= 8192:
            return "medium"
        if budget <= 24576:
            return "high"
        return "max"
    return None


def _is_system_reminder_text(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    pos = 0
    n = len(s)
    found = False
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if not s.startswith("<system-reminder>", pos):
            return False
        end = s.find("</system-reminder>", pos + len("<system-reminder>"))
        if end == -1:
            return False
        pos = end + len("</system-reminder>")
        found = True
    return found


def _is_tool_result_continuation_msg(msg: Mapping[str, Any]) -> bool:
    role = msg.get("role")
    role_norm = role.strip().lower() if isinstance(role, str) else ""
    if role_norm == "tool":
        return True
    if role_norm != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, (list, tuple)) or not content:
        return False
    saw_tool_result = False
    for blk in content:
        if not isinstance(blk, Mapping):
            return False
        btype = str(blk.get("type") or "").strip().lower()
        if btype == "tool_result":
            saw_tool_result = True
            continue
        if btype in ("text", "input_text"):
            txt = blk.get("text")
            if isinstance(txt, str) and _is_system_reminder_text(txt):
                continue
        return False
    return saw_tool_result


def _is_tool_calling_assistant_msg(msg: Mapping[str, Any]) -> bool:
    tcs = msg.get("tool_calls")
    if isinstance(tcs, (list, tuple)) and len(tcs) > 0:
        return True
    content = msg.get("content")
    if isinstance(content, (list, tuple)):
        for blk in content:
            if isinstance(blk, Mapping) and str(blk.get("type") or "").strip().lower() == "tool_use":
                return True
    return False


def extract_current_turn_output_config_effort(
    messages: Any,
    *,
    strict_named: bool = False,
) -> Any:
    """Extract per-message `output_config.effort` from the current trailing user turn only.

    Walks backwards through active tool-call continuation loops (`tool` messages or Anthropic
    `tool_result`-only / `<system-reminder>` `user` messages plus the preceding tool-calling
    `assistant` messages) back to the initiating user message, while stopping at any completed
    (non-tool-loop) `assistant` turn so a historical earlier turn's `output_config.effort` never
    overrides the current request's top-level effort or invalidates a 400K prefix/parked-turn cache.
    """
    if not isinstance(messages, (list, tuple)):
        return None
    in_tool_continuation = False
    for m_raw in reversed(messages):
        if not isinstance(m_raw, Mapping):
            continue
        role = m_raw.get("role")
        role_norm = role.strip().lower() if isinstance(role, str) else ""
        if role_norm == "assistant":
            if in_tool_continuation and _is_tool_calling_assistant_msg(m_raw):
                in_tool_continuation = False
                continue
            break
        oc = m_raw.get("output_config")
        if oc is not None:
            if not isinstance(oc, Mapping):
                raise ValueError("output_config must be an object")
            raw_e = oc.get("effort")
            if raw_e is not None:
                coerced = coerce_effort_value(raw_e, strict_named=strict_named)
                if coerced is not None:
                    return coerced
        if _is_tool_result_continuation_msg(m_raw):
            in_tool_continuation = True
        elif role_norm == "user":
            break
    return None


def _format_thinking_effort(reasoning_effort: Any) -> str:
    eff = 0.9 if reasoning_effort is None else reasoning_effort
    if isinstance(eff, str):
        key = eff.strip().lower()
        if key == "ultracode":
            key = "max"
        if key in INKLING2_EFFORT_MAP:
            num = INKLING2_EFFORT_MAP[key]
        else:
            try:
                cand = float(key)
                num = cand if math.isfinite(cand) else 0.9
            except ValueError:
                num = 0.9
    else:
        num = float(eff)
    num = max(0.0, min(0.99, num))
    val_str = "0" if num == 0.0 else f"{num:g}"
    return f"<|message_system|><|content_text|>Thinking effort level: {val_str}<|end_message|>"


def _resolve_reasoning_effort(reasoning_effort: Any = None, enable_thinking: Any = None) -> Any:
    if reasoning_effort is not None:
        return reasoning_effort
    if isinstance(enable_thinking, bool):
        return 0.9 if enable_thinking else 0.0
    if enable_thinking is not None:
        return enable_thinking
    return None


def _render_tool_declarations(tools: Sequence[dict[str, Any]] | None) -> str:
    if not tools:
        return ""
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
    if not specs:
        return ""
    return f"<|message_system|>tool_declare<|content_xml|>{_tojson_compact(specs, sort_keys=True)}<|end_message|>"


def _build_tool_call_id_to_name(messages: Sequence[dict[str, Any]]) -> dict[str, str]:
    tc_id_to_name: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])
    return tc_id_to_name


def _render_assistant_tool_calls(tool_calls: Sequence[Any]) -> list[str]:
    rendered: list[str] = []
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
            for k, v in args.items()
        )
        rendered.append(
            f"<|message_model|>{fname}<|content_invoke_tool_json|>"
            f'{{"name":{json.dumps(fname, ensure_ascii=False)},"args":{{{args_inner}}}}}<|end_message|>'
        )
    return rendered


def render_inkling2_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: Any = None,
    enable_thinking: Any = None,
) -> str:
    """Render OpenAI/Splice chat messages into exact Inkling 2 Small prompt format."""
    eff = _resolve_reasoning_effort(reasoning_effort, enable_thinking)
    out: list[str] = []

    tool_decl = _render_tool_declarations(tools)
    if tool_decl:
        out.append(tool_decl)

    tc_id_to_name = _build_tool_call_id_to_name(messages)

    effort_emitted = False
    for msg in messages:
        raw_role = str(msg.get("role", "user"))
        role = "system" if raw_role == "developer" else raw_role
        if role not in INKLING2_ROLE_TOKEN:
            role = "user"

        if not effort_emitted and role != "system":
            out.append(_format_thinking_effort(eff))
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
                    elif ptype in _IMAGE_PART_TYPES:
                        out.append(f"{rtok}<|content_image|><|unused_200054|><|end_message|>")

        if role == "assistant" and tool_calls:
            out.extend(_render_assistant_tool_calls(tool_calls))

        if role == "assistant":
            out.append(END_SAMPLING)

    if not effort_emitted:
        out.append(_format_thinking_effort(eff))

    return "".join(out)


def render_inkling_chat(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    enable_thinking: Any = None,
    *,
    reasoning_effort: Any = None,
) -> str:
    """Backwards-compatible alias for `render_inkling2_prompt`."""
    return render_inkling2_prompt(
        messages,
        tools=tools,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )


def _is_disallowed_media_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and _is_disallowed_media_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_disallowed_media_ip(ip.sixtofour):
            return True
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if _is_disallowed_media_ip(server_ip) or _is_disallowed_media_ip(client_ip):
                return True
    return False


def _allow_local_media_urls() -> bool:
    return os.environ.get("TORAD_ALLOW_LOCAL_IMAGE_URLS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def validate_public_media_url(url: str) -> list[Tuple[int, int, int, Tuple[Any, ...]]]:
    """Validate URL scheme/host and resolve DNS, rejecting non-public IPs unless opted in."""
    parsed = urlparse((url or "").strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Blocked unsupported media URL scheme: {scheme!r}")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError("Invalid media URL: missing hostname")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"Invalid media URL port: {exc}") from exc

    allow_local = _allow_local_media_urls()
    host_lower = host.lower().rstrip(".")
    if not allow_local and host_lower in (
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
    ):
        raise ValueError(f"Blocked non-public image URL host: {host!r}")

    # Direct IP literal check prior to DNS lookup
    ip_lit: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = None
    try:
        ip_lit = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        ip_lit = None
    if ip_lit is not None and not allow_local and _is_disallowed_media_ip(ip_lit):
        raise ValueError(f"Blocked private IP image URL: {host!r}")

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve media URL host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"Media URL host {host!r} resolved to zero addresses")

    validated_targets: list[Tuple[int, int, int, Tuple[Any, ...]]] = []
    for family, socktype, proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        ip_obj = ipaddress.ip_address(raw_ip)
        if not allow_local and _is_disallowed_media_ip(ip_obj):
            raise ValueError(f"Blocked non-public resolved IP {raw_ip} for media URL host {host!r}")
        validated_targets.append((family, socktype, proto, sockaddr))
    return validated_targets


def _connect_validated_targets(
    host: str,
    port: int,
    scheme: str,
    timeout: Any,
    source_address: Any = None,
) -> socket.socket:
    bracket_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    targets = validate_public_media_url(f"{scheme}://{bracket_host}:{port}/")
    eff_timeout = None if timeout is socket._GLOBAL_DEFAULT_TIMEOUT else timeout
    last_err: Optional[OSError] = None
    for family, socktype, proto, sockaddr in targets:
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(family, socktype, proto)
            if eff_timeout is not None:
                sock.settimeout(eff_timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as err:
            last_err = err
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    if last_err is not None:
        raise last_err
    raise OSError(f"Failed to connect to {host}:{port}")


class _SafeHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        self.sock = _connect_validated_targets(
            self.host, self.port, "http", self.timeout, self.source_address
        )


class _SafeHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        raw_sock = _connect_validated_targets(
            self.host, self.port, "https", self.timeout, self.source_address
        )
        server_hostname = self.host.rstrip(".")
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)


class _SafeHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_SafeHTTPConnection, req)


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self) -> None:
        super().__init__(context=ssl.create_default_context())

    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_SafeHTTPSConnection, req, context=self._context)


class _SafeMediaRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        try:
            resolved = urljoin(req.full_url, newurl)
            validate_public_media_url(resolved)
        except Exception:
            if fp is not None and hasattr(fp, "close"):
                try:
                    fp.close()
                except Exception:
                    pass
            raise
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _build_safe_media_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        _SafeHTTPHandler(),
        _SafeHTTPSHandler(),
        _SafeMediaRedirectHandler(),
    )


def fetch_safe_remote_media_bytes(
    url: str,
    *,
    timeout_s: float = 15.0,
    max_bytes: int = _MAX_REMOTE_IMAGE_BYTES,
) -> Tuple[str, bytes]:
    """Fetch remote HTTP(S) media bytes enforcing public-IP destination & redirect SSRF checks."""
    clean_url = (url or "").strip()
    validate_public_media_url(clean_url)
    req = urllib.request.Request(clean_url, headers={"User-Agent": "curl/8.5.0"})
    opener = _build_safe_media_opener()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            final_url = getattr(resp, "geturl", lambda: clean_url)()
            if final_url and final_url != clean_url:
                validate_public_media_url(final_url)
            hdrs = getattr(resp, "headers", None)
            raw_ctype = hdrs.get("Content-Type") if hdrs is not None and hasattr(hdrs, "get") else None
            ctype = (raw_ctype or "image/png").split(";", 1)[0].strip().lower() or "image/png"
            data = resp.read(max_bytes + 1)
    except urllib.error.URLError as exc:
        raise ValueError(f"Failed to fetch remote media URL {clean_url!r}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Network error fetching remote media URL {clean_url!r}: {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError(f"Remote media exceeds {max_bytes} byte limit")
    return ctype, data


def _decode_data_uri_or_b64(val: str) -> bytes:
    s = val.strip()
    s_low = s.lower()
    if s_low.startswith("data:"):
        header, sep, payload = s.partition(",")
        if not sep:
            raise ValueError("Invalid data URI: missing ',' delimiter")
        if ";base64" in header.lower():
            return base64.b64decode(payload)
        return payload.encode("utf-8")
    if s_low.startswith("http://") or s_low.startswith("https://"):
        _, data = fetch_safe_remote_media_bytes(s, timeout_s=15.0, max_bytes=_MAX_REMOTE_IMAGE_BYTES)
        return data
    return base64.b64decode(s)


def _extract_raw_image_bytes(part: dict[str, Any]) -> bytes:
    raw = part.get("bytes")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    data = part.get("data")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if isinstance(data, str) and data.strip():
        return _decode_data_uri_or_b64(data)

    img_url = part.get("image_url")
    if isinstance(img_url, dict):
        u = img_url.get("url") or img_url.get("data") or ""
        if isinstance(u, (bytes, bytearray, memoryview)):
            return bytes(u)
        if isinstance(u, str) and u.strip():
            return _decode_data_uri_or_b64(u)
    elif isinstance(img_url, str) and img_url.strip():
        return _decode_data_uri_or_b64(img_url)

    src = part.get("source")
    if isinstance(src, dict):
        st = src.get("type")
        if st == "base64" and isinstance(src.get("data"), str):
            return base64.b64decode(src["data"])
        if st == "url" and isinstance(src.get("url"), str):
            return _decode_data_uri_or_b64(src["url"])
        if isinstance(src.get("bytes"), (bytes, bytearray, memoryview)):
            return bytes(src["bytes"])

    url_direct = part.get("url")
    if isinstance(url_direct, str) and url_direct.strip():
        return _decode_data_uri_or_b64(url_direct)

    raise ValueError(f"Unsupported or empty image content part: {list(part.keys())}")


def _messages_contain_multimodal_parts(messages: Sequence[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in (
                "image",
                "input_image",
                "image_url",
                "image_bytes",
                "encoded_image",
                "pdf_bytes",
            ):
                return True
    return False


def _encode_image_part_for_prompt(
    part: dict[str, Any],
    vision_encoder: Optional[Any],
) -> tuple[list[int], Any]:
    ptype = part.get("type")
    if ptype == "encoded_image":
        toks = [int(t) for t in part["token_ids"]]
        return toks, part["embeddings"]

    raw_bytes = _extract_raw_image_bytes(part)
    if vision_encoder is not None:
        encoded = vision_encoder.encode_image_bytes(raw_bytes)
        return [int(t) for t in encoded.token_ids], encoded.embeddings

    # Geometry-exact token sizing fallback when `vision_encoder is None` (e.g. count_tokens / unit mocks)
    import ml_dtypes
    import numpy as np
    from models.inkling2_small.vision.inkling2v import (
        allocate_image_token_span,
        preprocess_inkling2v_image,
    )

    prep = preprocess_inkling2v_image(raw_bytes)
    toks = allocate_image_token_span(prep.sha256_hex, prep.n_vis)
    zero_emb = np.zeros((prep.n_vis, 4608), dtype=ml_dtypes.bfloat16)
    zero_emb.flags.writeable = False
    return toks, zero_emb


def render_inkling_multimodal_tokens(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    enable_thinking: Any = None,
    encode_text_fn: Callable[[str], list[int]] | None = None,
    vision_encoder: Optional[Any] = None,
    *,
    reasoning_effort: Any = None,
) -> Tuple[list[int], Tuple[Tuple[int, int, Any], ...]]:
    """Render Inkling 2 chat + multimodal vision parts into `(prompt_tokens, vision_spans)`.

    When no message contains image/PDF parts, delegates directly to
    `encode_text_fn(render_inkling2_prompt(...))` and returns `(tokens, ())`.
    """
    if callable(tools) and encode_text_fn is None:
        encode_text_fn = tools  # type: ignore[assignment]
        tools = None
    if encode_text_fn is None:
        raise ValueError("encode_text_fn is required for render_inkling_multimodal_tokens")

    eff = _resolve_reasoning_effort(reasoning_effort, enable_thinking)
    if not _messages_contain_multimodal_parts(messages):
        rendered = render_inkling2_prompt(messages, tools=tools, reasoning_effort=eff)
        return list(encode_text_fn(rendered)), ()

    text_buf: list[str] = []
    prompt_tokens: list[int] = []
    vision_spans: list[Tuple[int, int, Any]] = []

    def _flush_text() -> None:
        if text_buf:
            chunk_str = "".join(text_buf)
            text_buf.clear()
            if chunk_str:
                prompt_tokens.extend(encode_text_fn(chunk_str))

    tool_decl = _render_tool_declarations(tools)
    if tool_decl:
        text_buf.append(tool_decl)

    tc_id_to_name = _build_tool_call_id_to_name(messages)
    effort_emitted = False

    for msg in messages:
        raw_role = str(msg.get("role", "user"))
        role = "system" if raw_role == "developer" else raw_role
        if role not in INKLING2_ROLE_TOKEN:
            role = "user"

        if not effort_emitted and role != "system":
            text_buf.append(_format_thinking_effort(eff))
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
            text_buf.append(f"{rtok}<|content_thinking|>{rc}<|end_message|>")

        content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []
        if isinstance(content, str):
            if content or not (role == "assistant" and (tool_calls or rc)):
                text_buf.append(f"{rtok}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            expanded_parts: list[Any] = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "pdf_bytes":
                    from models.inkling2_small.vision.inkling2v import extract_pdf_multimodal_parts

                    expanded_parts.extend(extract_pdf_multimodal_parts(bytes(p["bytes"])))
                else:
                    expanded_parts.append(p)

            for part in expanded_parts:
                if isinstance(part, str):
                    text_buf.append(f"{rtok}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text"):
                        text_buf.append(f"{rtok}<|content_text|>{part.get('text', '')}<|end_message|>")
                    elif ptype in _IMAGE_PART_TYPES:
                        if role not in ("user", "tool"):
                            raise ValueError(
                                f"Image content is only supported for 'user' and 'tool' roles, got {role!r}"
                            )
                        text_buf.append(f"{rtok}{CONTENT_IMAGE}")
                        _flush_text()
                        img_toks, img_emb = _encode_image_part_for_prompt(part, vision_encoder)
                        start_idx = len(prompt_tokens)
                        prompt_tokens.extend(img_toks)
                        end_idx = len(prompt_tokens)
                        vision_spans.append((start_idx, end_idx, img_emb))
                        text_buf.append(END_MESSAGE)

        if role == "assistant" and tool_calls:
            text_buf.extend(_render_assistant_tool_calls(tool_calls))

        if role == "assistant":
            text_buf.append(END_SAMPLING)

    if not effort_emitted:
        text_buf.append(_format_thinking_effort(eff))

    _flush_text()
    return prompt_tokens, tuple(vision_spans)


_RAW_JSON_CTRL_ESCAPES: dict[str, str] = {
    "\n": r"\n",
    "\r": r"\r",
    "\t": r"\t",
    "\b": r"\b",
    "\f": r"\f",
}


def _escape_raw_json_string_controls(text: str) -> str:
    """Losslessly escape raw < 0x20 control characters occurring inside JSON string literals."""
    out: list[str] = []
    in_str = False
    esc = False
    changed = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
                code = ord(ch)
                if code < 0x20:
                    out.append("\\")
                    out.append(_RAW_JSON_CTRL_ESCAPES.get(ch, f"\\u{code:04x}"))
                    changed = True
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                esc = True
                out.append(ch)
                continue
            if ch == '"':
                in_str = False
                out.append(ch)
                continue
            code = ord(ch)
            if code < 0x20:
                out.append(_RAW_JSON_CTRL_ESCAPES.get(ch, f"\\u{code:04x}"))
                changed = True
                continue
            out.append(ch)
            continue
        if ch == '"':
            in_str = True
        out.append(ch)
    return "".join(out) if changed else text


@dataclass
class ParsedDelta:
    reasoning_delta: str = ""
    content_delta: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False


class Inkling2StreamParser:
    """Incremental parser turning Inkling 2 raw decoded pieces into OpenAI reasoning/content/tool deltas."""

    def __init__(self, *, stop_on_control_strings: bool = True) -> None:
        self._buf: str = ""
        self._mode: str = "idle"  # "idle" | "header" | "thinking" | "text" | "tool"
        self._stop_on_control_strings: bool = bool(stop_on_control_strings)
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
        self._tool_scan_in_str: bool = False
        self._tool_scan_esc: bool = False
        self.stopped: bool = False
        self.had_invalid_tool_json: bool = False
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
        self._tool_scan_in_str = False
        self._tool_scan_esc = False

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
        escaped_piece: Optional[list[str]] = None
        while i < n:
            ch = buf[i]
            if self._cur_tool_args_in_str:
                if self._cur_tool_args_esc:
                    self._cur_tool_args_esc = False
                    code = ord(ch)
                    if code < 0x20:
                        if escaped_piece is None:
                            escaped_piece = [buf[start:i]]
                        escaped_piece.append("\\")
                        escaped_piece.append(_RAW_JSON_CTRL_ESCAPES.get(ch, f"\\u{code:04x}"))
                        i += 1
                        continue
                elif ch == "\\":
                    self._cur_tool_args_esc = True
                elif ch == '"':
                    self._cur_tool_args_in_str = False
                elif ord(ch) < 0x20:
                    if escaped_piece is None:
                        escaped_piece = [buf[start:i]]
                    code = ord(ch)
                    escaped_piece.append(_RAW_JSON_CTRL_ESCAPES.get(ch, f"\\u{code:04x}"))
                    i += 1
                    continue
                if escaped_piece is not None:
                    escaped_piece.append(ch)
                i += 1
                continue
            if ch == '"':
                self._cur_tool_args_in_str = True
                if escaped_piece is not None:
                    escaped_piece.append(ch)
                i += 1
                continue
            if ch == "{":
                self._cur_tool_args_depth += 1
                if escaped_piece is not None:
                    escaped_piece.append(ch)
                i += 1
                continue
            if ch == "}":
                self._cur_tool_args_depth -= 1
                if escaped_piece is not None:
                    escaped_piece.append(ch)
                i += 1
                if self._cur_tool_args_depth == 0:
                    self._cur_tool_args_done = True
                    break
                continue
            if escaped_piece is not None:
                escaped_piece.append(ch)
            i += 1

        if i > start:
            piece = "".join(escaped_piece) if escaped_piece is not None else buf[start:i]
            self._cur_tool_args_pos = i
            delta.tool_call_deltas.append(
                {
                    "index": self._tool_index,
                    "function": {"arguments": piece},
                }
            )

    def _emit_tool(
        self, raw_json: str, delta: ParsedDelta, *, unterminated: bool = False
    ) -> None:
        raw_s = raw_json.strip()
        name = self._tool_name_hint.strip()
        args: Any = {}
        parse_ok = False
        try:
            obj = json.loads(raw_s)
        except json.JSONDecodeError:
            repaired_s = _escape_raw_json_string_controls(raw_s)
            if repaired_s != raw_s:
                try:
                    obj = json.loads(repaired_s)
                except json.JSONDecodeError:
                    obj = None
            else:
                obj = None
        if obj is not None:
            if isinstance(obj, dict) and not unterminated:
                parse_ok = True
                if obj.get("name"):
                    name = str(obj["name"])
                if "args" in obj:
                    args = obj["args"]
                elif "arguments" in obj:
                    args = obj["arguments"]
                elif "input" in obj:
                    args = obj["input"]
                if isinstance(args, str):
                    try:
                        parsed_inner = json.loads(args)
                        if not isinstance(parsed_inner, dict):
                            parse_ok = False
                    except json.JSONDecodeError:
                        parse_ok = False
                elif not isinstance(args, dict):
                    parse_ok = False
                if not name:
                    parse_ok = False
            elif isinstance(obj, dict):
                if obj.get("name"):
                    name = str(obj["name"])
                if "args" in obj:
                    args = obj["args"]
                elif "arguments" in obj:
                    args = obj["arguments"]
                elif "input" in obj:
                    args = obj["input"]
        else:
            args = {"raw": raw_s}
            parse_ok = False
        if not parse_ok:
            self.had_invalid_tool_json = True
        args_str = args if isinstance(args, str) else _tojson_compact(args, sort_keys=False)
        cid = self._cur_tool_id or f"call_{uuid.uuid4().hex[:12]}"
        public_tc: dict[str, Any] = {
            "index": self._tool_index,
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
        tc: dict[str, Any] = dict(public_tc)
        if not parse_ok:
            tc["_invalid_tool_json"] = True
        was_streamed = self._cur_tool_started
        self._tool_index += 1
        self._reset_cur_tool()
        self.all_tool_calls.append(tc)
        delta.tool_calls.append(tc)
        if not was_streamed:
            delta.tool_call_deltas.append(public_tc)

    def _append_literal_piece(self, piece: str, delta: ParsedDelta) -> None:
        """Append known-non-special token text directly without misinterpreting literal `<|...|>` strings."""
        if not piece:
            return
        if self._mode == "thinking":
            delta.reasoning_delta += piece
            self.full_reasoning.append(piece)
        elif self._mode == "text":
            delta.content_delta += piece
            self.full_content.append(piece)
        elif self._mode == "tool":
            self._tool_buf += piece
            self._stream_tool_progress(delta)
        elif self._mode == "header":
            self._tool_name_hint += piece
        elif piece.strip():
            self._mode = "text"
            delta.content_delta += piece
            self.full_content.append(piece)

    def feed(self, piece: str, *, is_special_token: Optional[bool] = None) -> ParsedDelta:
        delta = ParsedDelta()
        if self.stopped or not piece:
            delta.stopped = self.stopped
            return delta

        # Exact token-ID path from TPU scheduler: zero ambiguity between real special tokens and literal strings.
        if is_special_token is False:
            if self._buf:
                rem = self._buf
                self._buf = ""
                self._append_literal_piece(rem, delta)
            self._append_literal_piece(piece, delta)
            return delta
        if is_special_token is True:
            if self._buf:
                rem = self._buf
                self._buf = ""
                sub, _ = self._consume_text(rem, at_eof=True)
                delta.reasoning_delta += sub.reasoning_delta
                delta.content_delta += sub.content_delta
                delta.tool_calls.extend(sub.tool_calls)
                delta.tool_call_deltas.extend(sub.tool_call_deltas)
                if sub.stopped or self.stopped:
                    delta.stopped = True
                    return delta
            # A true special control token closes any unclosed quote state from malformed JSON immediately.
            self._tool_scan_in_str = False
            self._tool_scan_esc = False

        self._buf += piece

        while self._buf and not self.stopped:
            # Hold back any trailing partial `<|...` control tag (or single trailing `<`) until complete,
            # bounded by MAX_CONTROL_TAG_LEN and no whitespace so literal `<|` in prose/code never stalls.
            lt = self._buf.rfind("<|")
            tail = self._buf[lt:] if lt != -1 else ""
            partial_tail = ""
            if (
                lt != -1
                and "|>" not in tail
                and len(tail) < MAX_CONTROL_TAG_LEN
                and not any(ch.isspace() for ch in tail)
            ):
                ready = self._buf[:lt]
                partial_tail = tail
            elif self._buf.endswith("<"):
                ready = self._buf[:-1]
                partial_tail = "<"
            else:
                ready = self._buf

            if not ready:
                self._buf = partial_tail
                break

            self._buf = ""
            sub, held_tail = self._consume_text(ready, at_eof=False)
            delta.reasoning_delta += sub.reasoning_delta
            delta.content_delta += sub.content_delta
            delta.tool_calls.extend(sub.tool_calls)
            delta.tool_call_deltas.extend(sub.tool_call_deltas)
            if sub.stopped or self.stopped:
                self.stopped = True
                delta.stopped = True
                self._buf = ""
                return delta
            self._buf = held_tail + partial_tail
            if self._buf:
                break

        return delta

    @staticmethod
    def _is_control_followup(text: str, after_idx: int, *, at_eof: bool) -> bool:
        if after_idx >= len(text):
            return at_eof
        return (
            text.startswith(MSG_MODEL, after_idx)
            or text.startswith(CONTENT_TOOL_JSON, after_idx)
            or text.startswith(CONTENT_TEXT, after_idx)
            or text.startswith(CONTENT_THINKING, after_idx)
            or text.startswith(END_SAMPLING, after_idx)
            or text.startswith(ENDOFTEXT, after_idx)
        )

    @staticmethod
    def _is_possible_control_followup_prefix(text: str, after_idx: int) -> bool:
        if after_idx >= len(text):
            return True
        rem = text[after_idx:]
        if rem == "<":
            return True
        return (
            rem.startswith("<|")
            and "|>" not in rem
            and len(rem) < MAX_CONTROL_TAG_LEN
            and not any(ch.isspace() for ch in rem)
        )

    def _find_tool_end_boundary(
        self, text: str, pos: int, *, at_eof: bool = False
    ) -> Tuple[int, int, int, bool]:
        """Find the end of a tool JSON block while ignoring literal tags inside valid JSON strings.

        Returns `(end_idx, end_tag_len, hold_idx, is_stop)`. When scanning inside an open JSON string
        and an `<|end_message|>` or stop tag sits at the end of a non-EOF chunk (or before a partial
        `<|...` tag), returns `hold_idx = idx` so `feed()` holds the ambiguous tail until the next
        chunk or `flush()` resolves whether it is literal JSON content or an unclosed-quote recovery.
        """
        idx = pos
        n = len(text)
        in_str = self._tool_scan_in_str
        esc = self._tool_scan_esc
        while idx < n:
            ch = text[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                elif ch == "<" and idx + 1 < n and text[idx + 1] == "|":
                    if text.startswith(END_MESSAGE, idx):
                        after_idx = idx + len(END_MESSAGE)
                        if self._is_control_followup(text, after_idx, at_eof=at_eof):
                            self._tool_scan_in_str = False
                            self._tool_scan_esc = False
                            return idx, len(END_MESSAGE), -1, False
                        if not at_eof and self._is_possible_control_followup_prefix(text, after_idx):
                            self._tool_scan_in_str = in_str
                            self._tool_scan_esc = esc
                            return -1, 0, idx, False
                        idx = after_idx
                        continue
                    if self._stop_on_control_strings:
                        matched_stop = ""
                        for sm in STOP_CONTROL_STRINGS:
                            if text.startswith(sm, idx):
                                matched_stop = sm
                                break
                        if matched_stop:
                            after_idx = idx + len(matched_stop)
                            if self._is_control_followup(text, after_idx, at_eof=at_eof):
                                self._tool_scan_in_str = False
                                self._tool_scan_esc = False
                                return idx, len(matched_stop), -1, True
                            if not at_eof and self._is_possible_control_followup_prefix(
                                text, after_idx
                            ):
                                self._tool_scan_in_str = in_str
                                self._tool_scan_esc = esc
                                return -1, 0, idx, False
                            idx = after_idx
                            continue
                idx += 1
                continue
            if ch == '"':
                in_str = True
                idx += 1
                continue
            if ch == "<" and idx + 1 < n and text[idx + 1] == "|":
                if text.startswith(END_MESSAGE, idx):
                    self._tool_scan_in_str = False
                    self._tool_scan_esc = False
                    return idx, len(END_MESSAGE), -1, False
                if self._stop_on_control_strings:
                    for sm in STOP_CONTROL_STRINGS:
                        if text.startswith(sm, idx):
                            self._tool_scan_in_str = False
                            self._tool_scan_esc = False
                            return idx, len(sm), -1, True
                if (
                    text.startswith(MSG_MODEL, idx)
                    or text.startswith(CONTENT_TOOL_JSON, idx)
                    or text.startswith(CONTENT_TEXT, idx)
                    or text.startswith(CONTENT_THINKING, idx)
                ):
                    self._tool_scan_in_str = False
                    self._tool_scan_esc = False
                    return idx, 0, -1, False
            idx += 1
        self._tool_scan_in_str = in_str
        self._tool_scan_esc = esc
        return -1, 0, -1, False

    def _find_earliest_stop(self, text: str, pos: int) -> int:
        if not self._stop_on_control_strings:
            return -1
        best = -1
        for sm in STOP_CONTROL_STRINGS:
            idx = text.find(sm, pos)
            if idx != -1 and (best == -1 or idx < best):
                best = idx
        return best

    def _consume_text(self, text: str, *, at_eof: bool = False) -> Tuple[ParsedDelta, str]:
        delta = ParsedDelta()
        pos = 0
        n = len(text)
        while pos < n:
            if self._mode in ("idle", "header"):
                # Look for <|content_thinking|>, <|content_text|>, <|content_invoke_tool_json|>, or stop tags
                i_th = text.find(CONTENT_THINKING, pos)
                i_tx = text.find(CONTENT_TEXT, pos)
                i_tl = text.find(CONTENT_TOOL_JSON, pos)
                i_st = self._find_earliest_stop(text, pos)
                cands = [
                    (i, m)
                    for i, m in (
                        (i_th, "thinking"),
                        (i_tx, "text"),
                        (i_tl, "tool"),
                        (i_st, "stop"),
                    )
                    if i != -1
                ]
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
                if next_mode == "stop":
                    prefix = text[pos:idx]
                    if (
                        self._mode == "idle"
                        and prefix.strip()
                        and MSG_MODEL not in prefix
                        and not prefix.startswith("<|")
                    ):
                        self._mode = "text"
                        delta.content_delta += prefix
                        self.full_content.append(prefix)
                    self.stopped = True
                    delta.stopped = True
                    return delta, ""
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
                if self._mode == "tool":
                    end_i, end_tag_len, hold_i, is_stop = self._find_tool_end_boundary(
                        text, pos, at_eof=at_eof
                    )
                    if hold_i != -1:
                        chunk = text[pos:hold_i]
                        if chunk:
                            self._tool_buf += chunk
                            self._stream_tool_progress(delta)
                        return delta, text[hold_i:]
                else:
                    end_i = text.find(END_MESSAGE, pos)
                    end_tag_len = len(END_MESSAGE) if end_i != -1 else 0
                    stop_i = self._find_earliest_stop(text, pos)
                    is_stop = stop_i != -1 and (end_i == -1 or stop_i < end_i)
                    if is_stop:
                        end_i = stop_i
                        end_tag_len = 0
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
                if is_stop:
                    if self._mode == "tool" and self._tool_buf.strip():
                        self._emit_tool(self._tool_buf, delta, unterminated=True)
                        self._tool_buf = ""
                        self._mode = "idle"
                    self.stopped = True
                    delta.stopped = True
                    return delta, ""
                if end_i != -1:
                    if self._mode == "tool":
                        self._emit_tool(self._tool_buf, delta)
                        self._tool_buf = ""
                    self._tool_name_hint = ""
                    self._mode = "idle"
                    pos = end_i + end_tag_len
                else:
                    break
        return delta, ""

    def flush(self) -> ParsedDelta:
        delta = ParsedDelta(stopped=self.stopped)
        if self._buf:
            rem = self._buf
            self._buf = ""
            sub, _ = self._consume_text(rem, at_eof=True)
            delta.reasoning_delta += sub.reasoning_delta
            delta.content_delta += sub.content_delta
            delta.tool_calls.extend(sub.tool_calls)
            delta.tool_call_deltas.extend(sub.tool_call_deltas)
            if sub.stopped or self.stopped:
                self.stopped = True
                delta.stopped = True
        if self._mode == "tool" and self._tool_buf.strip():
            self._emit_tool(self._tool_buf, delta, unterminated=True)
            self._tool_buf = ""
            self._mode = "idle"
        return delta
