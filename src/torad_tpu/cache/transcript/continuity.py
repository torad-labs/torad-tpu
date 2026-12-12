"""Multi-turn BPE token continuity cache and zero-stall asynchronous turn parker.

Solves two real-world multi-session stalls under concurrent Claude Code / Splice agentic loops:

1. `TurnTranscriptTokenCache`:
   - Records the exact token IDs (`prompt_tokens + generated_assistant_tokens`) emitted on Turn N
     as untracked immutable `np.ndarray(dtype=np.int32)` buffers (`gc.is_tracked == False`, zero
     boxed Python `int` tuples) keyed by a canonical, key-order-insensitive, whitespace-insensitive
     digest of `(tools, reasoning_effort, messages[:k])`.
   - On Turn N+1 (`messages[:k] + [tool_result, ...]`), splices the exact recorded `prefix_tokens`
     (and `vision_spans`) for `messages[:k]` and encodes ONLY the newly appended suffix `messages[k:]`.
   - Supports `O(1)` post-turn hashing via `precomputed_input_digest` from `TurnEncodingPlan`.

2. `AsyncTurnParker`:
   - Moves the 105-145 MiB D2H `BoundarySnapshot` + `SubPageTailSnapshot` transfer out of
     `engine.close_session()` off the hot TPU decode thread (`< 0.2 ms` async `.copy_to_host_async()`
     initiation instead of a `150-400 ms` synchronous `jax.device_get` stall across all active users).
"""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import inspect
import json
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from torad_tpu.models.inkling2_small import chat as _chat_format_mod
from torad_tpu.models.inkling2_small.chat import (
    END_SAMPLING,
    INKLING2_ROLE_TOKEN,
    _format_thinking_effort,
    _tojson_compact,
    render_inkling2_prompt,
)

_IMAGE_PART_TYPES = frozenset(("image", "input_image", "image_url", "image_bytes", "encoded_image"))
_DOC_PART_TYPES = frozenset(("document", "file", "input_file"))


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, list):
        return [_canonicalize_json_value(x) for x in val]
    return val


_B64_WS_TRANS = str.maketrans("", "", " \t\r\n")


def decode_strict_base64(raw: str) -> bytes:
    """Decode base64 after stripping RFC 4648/MIME ASCII whitespace, strictly rejecting invalid chars."""
    cleaned = raw.translate(_B64_WS_TRANS)
    if not cleaned:
        raise ValueError("base64 data cannot be empty")
    return base64.b64decode(cleaned, validate=True)


def _decode_data_uri_or_b64(raw_str: str) -> Optional[bytes]:
    s = raw_str.strip()
    if not s:
        return None
    if s.startswith("data:"):
        comma = s.find(",")
        if comma < 0:
            return None
        meta = s[5:comma].lower()
        payload = s[comma + 1 :]
        if ";base64" in meta:
            try:
                return decode_strict_base64(payload)
            except (binascii.Error, ValueError):
                return None
        return payload.encode("utf-8")
    try:
        return decode_strict_base64(s)
    except (binascii.Error, ValueError):
        return None


def _canonical_media_part_record(part: dict[str, Any]) -> dict[str, str]:
    """Compute a typed deterministic SHA-256 record for image/document parts without dumping MBs to JSON."""
    ptype = str(part.get("type", ""))
    kind = "document" if ptype in _DOC_PART_TYPES else "image"

    if ptype == "encoded_image":
        toks = part.get("token_ids")
        tok_sha = ""
        if toks is not None:
            arr = np.asarray(_to_immutable_token_array(toks), dtype="<i4")
            tok_sha = hashlib.sha256(arr.tobytes()).hexdigest()
        emb = part.get("embeddings")
        emb_sha = ""
        if emb is not None:
            emb_arr = np.ascontiguousarray(np.asarray(emb))
            hdr = f"{emb_arr.shape}:{emb_arr.dtype}:".encode("ascii")
            emb_sha = hashlib.sha256(hdr + emb_arr.view(np.uint8).tobytes()).hexdigest()
        return {"t": "encoded_image", "tok_sha": tok_sha, "emb_sha": emb_sha}

    raw_bytes = part.get("bytes")
    if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        b_mv = memoryview(raw_bytes)
        sha_cached = part.get("sha256")
        sha = (
            sha_cached
            if (isinstance(sha_cached, str) and len(sha_cached) == 64)
            else hashlib.sha256(b_mv).hexdigest()
        )
        return {"t": kind, "sha256": sha, "nbytes": str(len(b_mv))}

    sha_only = part.get("sha256")
    if isinstance(sha_only, str) and len(sha_only) >= 16:
        return {"t": kind, "sha256": sha_only}

    if ptype in ("image_url", "input_image", "image"):
        img_u = part.get("image_url")
        url_str: Optional[str] = None
        if isinstance(img_u, dict):
            u = img_u.get("url")
            if isinstance(u, str):
                url_str = u
        elif isinstance(img_u, str):
            url_str = img_u
        elif isinstance(part.get("url"), str):
            url_str = part["url"]

        if url_str is not None:
            if url_str.startswith("data:"):
                dec = _decode_data_uri_or_b64(url_str)
                if dec is not None:
                    return {"t": "image", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
                return {"t": "image_invalid_data", "sha256": hashlib.sha256(url_str.encode("utf-8")).hexdigest()}
            if url_str:
                return {"t": "image_url", "url": url_str}

        src = part.get("source")
        if isinstance(src, dict):
            stype = src.get("type")
            if stype == "bytes" and isinstance(src.get("bytes"), (bytes, bytearray, memoryview)):
                b_src = memoryview(src["bytes"])
                return {"t": "image", "sha256": hashlib.sha256(b_src).hexdigest(), "nbytes": str(len(b_src))}
            if stype == "base64" and isinstance(src.get("data"), str) and src["data"]:
                dec = _decode_data_uri_or_b64(src["data"])
                if dec is not None:
                    return {"t": "image", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
                return {"t": "image_invalid_b64", "sha256": hashlib.sha256(src["data"].encode("utf-8")).hexdigest()}
            if stype == "url" and isinstance(src.get("url"), str) and src["url"]:
                u_s = src["url"]
                if u_s.startswith("data:"):
                    dec = _decode_data_uri_or_b64(u_s)
                    if dec is not None:
                        return {"t": "image", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
                    return {"t": "image_invalid_data", "sha256": hashlib.sha256(u_s.encode("utf-8")).hexdigest()}
                return {"t": "image_url", "url": u_s}
        if isinstance(part.get("data"), str) and part["data"]:
            dec = _decode_data_uri_or_b64(part["data"])
            if dec is not None:
                return {"t": "image", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
        return {"t": "image_empty", "ptype": ptype}

    if ptype in _DOC_PART_TYPES:
        f_obj = part.get("file") if isinstance(part.get("file"), dict) else part
        fdata = f_obj.get("file_data") or f_obj.get("data")
        if isinstance(fdata, str) and fdata:
            dec = _decode_data_uri_or_b64(fdata)
            if dec is not None:
                return {"t": "document", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
            return {"t": "document_raw", "sha256": hashlib.sha256(fdata.encode("utf-8")).hexdigest()}
        src = part.get("source")
        if isinstance(src, dict) and isinstance(src.get("data"), str) and src["data"]:
            dec = _decode_data_uri_or_b64(src["data"])
            if dec is not None:
                return {"t": "document", "sha256": hashlib.sha256(dec).hexdigest(), "nbytes": str(len(dec))}
            return {"t": "document_raw", "sha256": hashlib.sha256(src["data"].encode("utf-8")).hexdigest()}
        return {"t": "document_empty", "ptype": ptype}

    return {"t": "media_other", "ptype": ptype}


def _canonical_content_parts(
    content: Any, *, role: str = "user", has_tool_calls_or_rc: bool = False
) -> list[dict[str, str]]:
    """Build typed canonical content records so media digests never alias literal user text."""
    if content is None:
        return [] if (role == "assistant" and has_tool_calls_or_rc) else [{"t": "text", "v": ""}]
    if isinstance(content, str):
        if not content and role == "assistant" and has_tool_calls_or_rc:
            return []
        return [{"t": "text", "v": content}]
    if isinstance(content, list):
        records: list[dict[str, str]] = []
        for part in content:
            if isinstance(part, str):
                records.append({"t": "text", "v": part})
            elif isinstance(part, dict):
                ptype = str(part.get("type", "text"))
                if ptype in ("text", "input_text", "output_text"):
                    records.append({"t": "text", "v": str(part.get("text", ""))})
                elif ptype in _IMAGE_PART_TYPES or ptype in _DOC_PART_TYPES:
                    records.append(_canonical_media_part_record(part))
                else:
                    records.append({"t": "unknown", "ptype": ptype})
        if not records and not (role == "assistant" and has_tool_calls_or_rc):
            return [{"t": "text", "v": ""}]
        return records
    return [{"t": "text", "v": str(content)}]


def canonical_tools_digest(tools: Optional[Sequence[dict[str, Any]]], reasoning_effort: Any) -> bytes:
    """Compute a deterministic 16-byte BLAKE2b digest for `(tools, reasoning_effort)`."""
    specs: list[dict[str, Any]] = []
    if tools:
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            specs.append(
                {
                    "description": str(fn.get("description") or ""),
                    "name": str(fn.get("name") or ""),
                    "parameters": _canonicalize_json_value(
                        fn.get("parameters") or fn.get("input_schema") or {}
                    ),
                    "type": str(tool.get("type") or "function"),
                }
            )
    eff_str = _format_thinking_effort(reasoning_effort)
    payload = _tojson_compact({"effort": eff_str, "tools": specs}, sort_keys=True).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def _msg_canonical_bytes(
    msg: dict[str, Any],
    *,
    tc_id_to_name: Optional[dict[str, str]] = None,
) -> bytes:
    """Serialize one message into canonical UTF-8 bytes without expanding raw base64 images/PDFs."""
    raw_role = str(msg.get("role", "user"))
    role = "system" if raw_role == "developer" else raw_role
    if role not in INKLING2_ROLE_TOKEN:
        role = "user"

    name = str(msg.get("name") or "")
    if role == "tool" and not name and tc_id_to_name is not None:
        name = str(tc_id_to_name.get(str(msg.get("tool_call_id", "")), ""))

    rc = str(msg.get("reasoning_content") or "") if role == "assistant" else ""

    norm_tcs: list[dict[str, Any]] = []
    if role == "assistant":
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            fname = str(fn.get("name") or "")
            raw_args = fn.get("arguments", fn.get("input", {}))
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed = {"_raw": raw_args}
            else:
                parsed = raw_args
            norm_tcs.append(
                {
                    "name": fname,
                    "args": _canonicalize_json_value(parsed),
                }
            )

    parts_canon = _canonical_content_parts(
        msg.get("content"),
        role=role,
        has_tool_calls_or_rc=bool(norm_tcs or rc),
    )

    canon_obj = {
        "role": role,
        "name": name,
        "rc": rc,
        "parts": parts_canon,
        "tcs": norm_tcs,
        "tc_id": str(msg.get("tool_call_id") or "") if role == "tool" else "",
    }
    return _tojson_compact(canon_obj, sort_keys=True).encode("utf-8")


def canonical_message_digest(
    msg: dict[str, Any],
    *,
    tc_id_to_name: Optional[dict[str, str]] = None,
) -> bytes:
    """Compute a key-order-insensitive, whitespace-insensitive 16-byte digest of one chat message."""
    return hashlib.blake2b(
        _msg_canonical_bytes(msg, tc_id_to_name=tc_id_to_name), digest_size=16
    ).digest()


def compute_cumulative_transcript_digests(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    reasoning_effort: Any = None,
) -> list[bytes]:
    """Return cumulative rolling 16-byte digests `D[i]` for `messages[:i+1]` (`0 <= i < len(messages)`)."""
    if not messages:
        return []
    tc_id_to_name: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    prev = canonical_tools_digest(tools, reasoning_effort)
    out: list[bytes] = []
    for msg in messages:
        m_dig = canonical_message_digest(msg, tc_id_to_name=tc_id_to_name)
        prev = hashlib.blake2b(prev + m_dig, digest_size=16).digest()
        out.append(prev)
    return out


def _part_has_encodable_image(part: Any, *, has_vision_encoder: bool) -> bool:
    if not isinstance(part, dict):
        return False
    ptype = part.get("type")
    if ptype == "encoded_image":
        return True
    if not has_vision_encoder:
        return False
    if ptype == "image_bytes":
        return isinstance(part.get("bytes"), (bytes, bytearray, memoryview))
    if ptype in ("image", "input_image", "image_url"):
        return True
    return False


def _messages_have_encodable_images(
    messages: Sequence[dict[str, Any]], *, has_vision_encoder: bool
) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if _part_has_encodable_image(part, has_vision_encoder=has_vision_encoder):
                    return True
    return False


def _extract_image_bytes_from_part(part: dict[str, Any]) -> Optional[bytes]:
    raw = part.get("bytes")
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, (bytearray, memoryview)):
        return bytes(raw)
    img_u = part.get("image_url")
    url_str: Optional[str] = None
    if isinstance(img_u, dict) and isinstance(img_u.get("url"), str):
        url_str = img_u["url"]
    elif isinstance(img_u, str):
        url_str = img_u
    elif isinstance(part.get("url"), str):
        url_str = part["url"]
    if url_str is not None and url_str.startswith("data:"):
        return _decode_data_uri_or_b64(url_str)
    src = part.get("source")
    if isinstance(src, dict):
        stype = src.get("type")
        if stype == "bytes" and isinstance(src.get("bytes"), (bytes, bytearray, memoryview)):
            return bytes(src["bytes"])
        if stype == "base64" and isinstance(src.get("data"), str):
            return _decode_data_uri_or_b64(src["data"])
        if stype == "url" and isinstance(src.get("url"), str) and src["url"].startswith("data:"):
            return _decode_data_uri_or_b64(src["url"])
    if isinstance(part.get("data"), str):
        return _decode_data_uri_or_b64(part["data"])
    return None


def _encode_vision_part(
    part: dict[str, Any], vision_encoder: Optional[Any]
) -> Optional[tuple[list[int], Any]]:
    if part.get("type") == "encoded_image":
        toks = [int(t) for t in part["token_ids"]]
        return toks, part["embeddings"]
    if vision_encoder is None:
        return None
    img_bytes = _extract_image_bytes_from_part(part)
    if img_bytes is None:
        return None
    enc = vision_encoder.encode_image_bytes(img_bytes)
    return [int(t) for t in enc.token_ids], enc.embeddings


def _render_multimodal_messages_segment(
    all_messages: Sequence[dict[str, Any]],
    start_index: int,
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    reasoning_effort: Any = None,
    encode_text_fn: Callable[[str], list[int]],
    vision_encoder: Optional[Any] = None,
) -> tuple[list[int], tuple[tuple[int, int, Any], ...]]:
    """Render `all_messages[start_index:]` (full prompt when `start_index == 0`) with exact vision spans."""
    if start_index == 0:
        ext_fn = getattr(_chat_format_mod, "render_inkling_multimodal_tokens", None)
        if callable(ext_fn):
            try:
                params = inspect.signature(ext_fn).parameters
            except (TypeError, ValueError):
                params = {}
            kw: dict[str, Any] = {
                "tools": tools,
                "encode_text_fn": encode_text_fn,
                "vision_encoder": vision_encoder,
            }
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "reasoning_effort" in params or has_var_kw:
                kw["reasoning_effort"] = reasoning_effort
            elif "enable_thinking" in params:
                kw["enable_thinking"] = str(reasoning_effort or "").strip().lower() != "none"
            toks, spans = ext_fn(all_messages, **kw)
            return list(toks), tuple(spans)

    token_out: list[int] = []
    vision_spans: list[tuple[int, int, Any]] = []
    text_buf: list[str] = []

    def _flush_text() -> None:
        if not text_buf:
            return
        joined = "".join(text_buf)
        text_buf.clear()
        if joined:
            token_out.extend(encode_text_fn(joined))

    if start_index == 0 and tools:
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
            text_buf.append("<|message_system|>tool_declare<|content_xml|>")
            text_buf.append(_tojson_compact(specs, sort_keys=True))
            text_buf.append("<|end_message|>")

    tc_id_to_name: dict[str, str] = {}
    for msg in all_messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    effort_emitted = any(
        str(m.get("role", "user")) not in ("system", "developer")
        for m in all_messages[:start_index]
    )

    for msg in all_messages[start_index:]:
        raw_role = str(msg.get("role", "user"))
        role = "system" if raw_role == "developer" else raw_role
        if role not in INKLING2_ROLE_TOKEN:
            role = "user"

        if not effort_emitted and role != "system":
            text_buf.append(_format_thinking_effort(reasoning_effort))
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
            for part in content:
                if isinstance(part, str):
                    text_buf.append(f"{rtok}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text", "output_text"):
                        text_buf.append(f"{rtok}<|content_text|>{part.get('text', '')}<|end_message|>")
                    elif ptype in _IMAGE_PART_TYPES:
                        enc_vis = _encode_vision_part(part, vision_encoder)
                        if enc_vis is not None:
                            vis_ids, vis_emb = enc_vis
                            text_buf.append(f"{rtok}<|content_image|>")
                            _flush_text()
                            s_idx = len(token_out)
                            token_out.extend(vis_ids)
                            e_idx = len(token_out)
                            vision_spans.append((s_idx, e_idx, vis_emb))
                            text_buf.append("<|end_message|>")
                        else:
                            text_buf.append(f"{rtok}<|content_image|><|unused_200054|><|end_message|>")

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
                    for k, v in args.items()
                )
                text_buf.append(
                    f"<|message_model|>{fname}<|content_invoke_tool_json|>"
                    f'{{"name":{json.dumps(fname, ensure_ascii=False)},"args":{{{args_inner}}}}}<|end_message|>'
                )

        if role == "assistant":
            text_buf.append(END_SAMPLING)

    if not effort_emitted:
        text_buf.append(_format_thinking_effort(reasoning_effort))

    _flush_text()
    return token_out, tuple(vision_spans)


def render_inkling2_suffix_messages(
    all_messages: Sequence[dict[str, Any]],
    start_index: int,
    *,
    reasoning_effort: Any = None,
) -> str:
    """Render strictly `all_messages[start_index:]` as an exact string suffix of `render_inkling2_prompt`."""
    if start_index <= 0:
        raise ValueError("start_index must be >= 1 for suffix rendering")
    if start_index >= len(all_messages):
        return ""

    tc_id_to_name: dict[str, str] = {}
    for msg in all_messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    effort_already_emitted = any(
        (str(m.get("role", "user")) not in ("system", "developer"))
        for m in all_messages[:start_index]
    )

    out: list[str] = []
    effort_emitted = effort_already_emitted
    for msg in all_messages[start_index:]:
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
                    for k, v in args.items()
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


_MIN_INT32_TOKEN: int = -2_147_483_648
_MAX_INT32_TOKEN: int = 2_147_483_647
DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS = 16_777_216  # 64 MiB of int32 token IDs
_GIL_YIELD_CHUNK = 4096


def _vision_spans_token_weight(vision_spans: Sequence[tuple[int, int, Any]]) -> int:
    """Return `emb.nbytes // 4` int32-equivalent weight summed across `vision_spans`."""
    total_bytes = 0
    for span in vision_spans:
        if len(span) >= 3 and span[2] is not None:
            emb = span[2]
            nb = getattr(emb, "nbytes", None)
            if nb is not None:
                total_bytes += int(nb)
            else:
                total_bytes += int(np.asarray(emb).nbytes)
    return max(0, total_bytes // 4)


class _TurnCacheEntry:
    """Compact cache entry holding an immutable untracked `np.ndarray` (`gc.is_tracked == False`)."""

    __slots__ = ("tokens", "timestamp", "vision_spans", "weight")

    def __init__(
        self,
        tokens: np.ndarray,
        timestamp: float,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
        weight: Optional[int] = None,
    ) -> None:
        self.tokens = tokens
        self.timestamp = timestamp
        self.vision_spans = vision_spans
        self.weight = (
            int(weight)
            if weight is not None
            else tokens.nbytes // 4 + _vision_spans_token_weight(vision_spans)
        )

    def __len__(self) -> int:
        return 2

    def __iter__(self):
        yield self.tokens
        yield self.timestamp

    def __getitem__(self, idx: int) -> Any:
        if idx == 0:
            return self.tokens
        if idx == 1:
            return self.timestamp
        raise IndexError(idx)


def _validate_and_cast_int32_chunk(sub: Any) -> np.ndarray:
    """Validate 1D integer tokens: return `np.int32` when in `[-2^31, 2^31-1]` or lossless `np.int64` (never wrap)."""
    if isinstance(sub, (list, tuple)) and any(isinstance(x, bool) for x in sub):
        raise ValueError("token ID must be an integer, got bool")
    try:
        raw = np.asarray(sub)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"token ID outside signed 64-bit integer range: {exc}"
        ) from exc
    if raw.ndim != 1:
        raise ValueError(f"token_ids must be 1D, got shape {raw.shape}")
    if raw.size == 0:
        return np.empty(0, dtype=np.int32)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"token ID must be an integer, got dtype {raw.dtype}"
        )
    if raw.dtype != np.int32:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < -(1 << 63) or hi > (1 << 63) - 1:
            raise ValueError(
                f"token ID outside signed 64-bit range: min={lo}, max={hi}"
            )
        if lo < _MIN_INT32_TOKEN or hi > _MAX_INT32_TOKEN:
            return np.ascontiguousarray(raw, dtype=np.int64)
    return np.ascontiguousarray(raw, dtype=np.int32)


def _to_immutable_token_array(token_ids: Any) -> np.ndarray:
    """Convert `token_ids` into an immutable `np.int32` array (or lossless `np.int64` without wraparound)."""
    if isinstance(token_ids, np.ndarray):
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be 1D, got shape {token_ids.shape}")
        if token_ids.dtype == np.int32:
            arr = (
                np.ascontiguousarray(token_ids).copy()
                if (token_ids.flags.writeable or not token_ids.flags.c_contiguous)
                else token_ids
            )
        else:
            arr = _validate_and_cast_int32_chunk(token_ids)
            if arr.flags.writeable or arr.base is not None:
                arr = arr.copy()
    elif isinstance(token_ids, (list, tuple)) and len(token_ids) > _GIL_YIELD_CHUNK:
        n = len(token_ids)
        chunks: list[np.ndarray] = []
        needs_i64 = False
        for off in range(0, n, _GIL_YIELD_CHUNK):
            end = min(n, off + _GIL_YIELD_CHUNK)
            ch = _validate_and_cast_int32_chunk(token_ids[off:end])
            if ch.dtype == np.int64:
                needs_i64 = True
            chunks.append(ch)
            if end < n:
                time.sleep(0)
        target_dt = np.int64 if needs_i64 else np.int32
        arr = np.empty(n, dtype=target_dt)
        pos = 0
        for ch in chunks:
            m = int(ch.shape[0])
            arr[pos : pos + m] = ch
            pos += m
    else:
        seq = token_ids if isinstance(token_ids, (list, tuple)) else list(token_ids)
        arr = _validate_and_cast_int32_chunk(seq)
        if arr.flags.writeable or arr.base is not None:
            arr = arr.copy()
    arr.flags.writeable = False
    return arr


def _array_to_plain_list(arr: np.ndarray) -> list[int]:
    """Unbox an `np.ndarray` into `list[int]`, yielding the GIL across large prompts."""
    n = int(arr.shape[0])
    if n <= _GIL_YIELD_CHUNK:
        return arr.tolist()
    out: list[int] = []
    for off in range(0, n, _GIL_YIELD_CHUNK):
        end = min(n, off + _GIL_YIELD_CHUNK)
        out.extend(arr[off:end].tolist())
        if end < n:
            time.sleep(0)
    return out


class TurnEncodingPlan(list):
    """List-compatible encoding plan carrying `last_message_digest`, `vision_spans`, and `token_array`."""

    __slots__ = (
        "last_message_digest",
        "vision_spans",
        "matched_messages",
        "token_array",
        "_plain_tokens",
    )

    def __init__(
        self,
        tokens: Sequence[int],
        *,
        last_message_digest: Optional[bytes] = None,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
        matched_messages: int = 0,
        token_array: Optional[np.ndarray] = None,
        plain_tokens: Optional[list[int]] = None,
    ) -> None:
        if plain_tokens is None and type(tokens) is list:
            plain_tokens = tokens  # type: ignore[assignment]
        super().__init__(plain_tokens if plain_tokens is not None else tokens)
        self.last_message_digest = last_message_digest
        self.vision_spans = tuple(vision_spans)
        self.matched_messages = int(matched_messages)
        self.token_array = token_array
        self._plain_tokens = plain_tokens

    @property
    def tokens(self) -> list[int]:
        return self

    def as_plain_list(self) -> list[int]:
        """Return an owned plain `list[int]` (materialized in worker threads, never on the event loop)."""
        if self._plain_tokens is not None and len(self._plain_tokens) == len(self):
            return self._plain_tokens
        if self.token_array is not None and int(self.token_array.shape[0]) == len(self):
            plain = _array_to_plain_list(self.token_array)
        else:
            n = len(self)
            if n <= _GIL_YIELD_CHUNK:
                plain = list(self)
            else:
                plain = []
                for off in range(0, n, _GIL_YIELD_CHUNK):
                    end = min(n, off + _GIL_YIELD_CHUNK)
                    plain.extend(self[off:end])
                    if end < n:
                        time.sleep(0)
        self._plain_tokens = plain
        return plain


class TurnTranscriptTokenCache:
    """Thread-safe LRU mapping canonical transcript prefix digests -> immutable `np.int32` arrays."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        max_total_tokens: int = DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS,
        ttl_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_total_tokens = max(1, int(max_total_tokens))
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: "OrderedDict[bytes, _TurnCacheEntry]" = OrderedDict()
        self._total_tokens: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions = 0
        self.spliced_tokens_total: int = 0

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    @property
    def token_bytes(self) -> int:
        with self._lock:
            return sum(len(e.tokens) * e.tokens.itemsize for e in self._entries.values())

    @staticmethod
    def _normalize_key(key: bytes | str) -> bytes:
        if isinstance(key, bytes):
            return key
        if isinstance(key, str):
            return key.encode("utf-8")
        raise TypeError(f"cache key must be bytes or str, got {type(key).__name__}")

    def _evict_expired_and_over_budget_locked(self, now: float) -> None:
        if self.ttl_s > 0:
            stale = [k for k, entry in self._entries.items() if (now - entry.timestamp) > self.ttl_s]
            for k in stale:
                entry = self._entries.pop(k)
                self._total_tokens -= entry.weight
                self.evictions += 1
        while self._entries and (
            len(self._entries) > self.max_entries or self._total_tokens > self.max_total_tokens
        ):
            _, entry = self._entries.popitem(last=False)
            self._total_tokens -= entry.weight
            self.evictions += 1

    def get_prefix_tokens(
        self,
        digest: bytes | str,
        start: int = 0,
        stop: Optional[int] = None,
    ) -> list[int] | None:
        """Look up `digest` (updating LRU recency) and return `tokens[start:stop]` as `list[int]`."""
        key = self._normalize_key(digest)
        now = float(self._clock())
        with self._lock:
            self._evict_expired_and_over_budget_locked(now)
            hit = self._entries.get(key)
            if hit is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key, last=True)
            hit.timestamp = now
            self.hits += 1
            buf = hit.tokens
        return _array_to_plain_list(buf[start:stop])

    def record_prefix_tokens(
        self,
        digest: bytes,
        token_ids: Sequence[int] | np.ndarray,
        *,
        vision_spans: Sequence[tuple[int, int, Any]] = (),
    ) -> None:
        digest = self._normalize_key(digest)
        arr = _to_immutable_token_array(token_ids)
        n_toks = int(arr.shape[0])
        if n_toks == 0:
            return
        spans_tuple = tuple(vision_spans) if vision_spans else ()
        entry_weight = arr.nbytes // 4 + _vision_spans_token_weight(spans_tuple)
        if entry_weight > self.max_total_tokens:
            return
        now = float(self._clock())
        with self._lock:
            old = self._entries.pop(digest, None)
            if old is not None:
                self._total_tokens -= old.weight
            self._entries[digest] = _TurnCacheEntry(arr, now, spans_tuple, entry_weight)
            self._total_tokens += entry_weight
            self._evict_expired_and_over_budget_locked(now)

    def record_completed_turn(
        self,
        messages: Sequence[dict[str, Any]],
        assistant_message: dict[str, Any],
        prompt_tokens: Sequence[int] | np.ndarray,
        generated_tokens_before_eos: Sequence[int] | np.ndarray,
        end_sampling_token_id: int,
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
        precomputed_input_digest: Optional[bytes] = None,
        vision_spans: Sequence[tuple[int, int, Any]] = (),
    ) -> bytes:
        """Record the completed `(messages + [assistant_message])` turn in `O(1)` when `precomputed_input_digest` is given."""
        p_arr: Optional[np.ndarray] = None
        has_input = False
        if precomputed_input_digest is not None:
            with self._lock:
                cached_in = self._entries.get(precomputed_input_digest)
            if (
                cached_in is not None
                and cached_in.tokens.dtype == np.int32
                and int(cached_in.tokens.shape[0]) == len(prompt_tokens)
            ):
                p_arr = cached_in.tokens
                has_input = True
        if p_arr is None:
            tok_arr_attr = getattr(prompt_tokens, "token_array", None)
            if (
                isinstance(tok_arr_attr, np.ndarray)
                and tok_arr_attr.ndim == 1
                and tok_arr_attr.dtype == np.int32
                and int(tok_arr_attr.shape[0]) == len(prompt_tokens)
            ):
                p_arr = _to_immutable_token_array(tok_arr_attr)
            else:
                p_arr = _to_immutable_token_array(prompt_tokens)
        g_arr = (
            _to_immutable_token_array(generated_tokens_before_eos)
            if len(generated_tokens_before_eos) > 0
            else np.empty(0, dtype=np.int32)
        )
        if isinstance(end_sampling_token_id, bool) or not isinstance(end_sampling_token_id, (int, np.integer)):
            raise ValueError("end_sampling_token_id must be a signed 32-bit integer")
        eos_int = int(end_sampling_token_id)
        if eos_int < _MIN_INT32_TOKEN or eos_int > _MAX_INT32_TOKEN:
            raise ValueError(
                f"end_sampling_token_id {eos_int} outside signed 32-bit int32 range "
                f"[{_MIN_INT32_TOKEN}, {_MAX_INT32_TOKEN}]"
            )
        n_p = int(p_arr.shape[0])
        n_g = int(g_arr.shape[0])
        full_arr = np.empty(n_p + n_g + 1, dtype=np.result_type(p_arr, g_arr))
        if n_p:
            full_arr[:n_p] = p_arr
        if n_g:
            full_arr[n_p : n_p + n_g] = g_arr
        full_arr[n_p + n_g] = eos_int
        full_arr.flags.writeable = False

        if precomputed_input_digest is not None:
            if not has_input:
                with self._lock:
                    has_input = precomputed_input_digest in self._entries
            if not has_input and n_p > 0:
                self.record_prefix_tokens(precomputed_input_digest, p_arr, vision_spans=vision_spans)
            a_dig = canonical_message_digest(assistant_message)
            completed_digest = hashlib.blake2b(precomputed_input_digest + a_dig, digest_size=16).digest()
            self.record_prefix_tokens(completed_digest, full_arr, vision_spans=vision_spans)
            return completed_digest

        combined = list(messages) + [assistant_message]
        digests = compute_cumulative_transcript_digests(
            combined, tools=tools, reasoning_effort=reasoning_effort
        )
        if len(digests) >= 2 and messages:
            has_non_sys = any(
                str(m.get("role", "user")) not in ("system", "developer") for m in messages
            )
            if has_non_sys:
                self.record_prefix_tokens(digests[-2], p_arr, vision_spans=vision_spans)
        self.record_prefix_tokens(digests[-1], full_arr, vision_spans=vision_spans)
        return digests[-1]

    def encode_with_continuity(
        self,
        tokenizer: Any,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
        vision_encoder: Optional[Any] = None,
    ) -> TurnEncodingPlan:
        """Encode `(messages, tools, reasoning_effort)`, splicing the longest cached exact token prefix."""
        def _enc_text(txt: str) -> list[int]:
            ids = tokenizer.encode(txt, add_special_tokens=False).ids
            return ids if type(ids) is list else list(ids)

        if not messages:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            toks = _enc_text(prompt_str)
            eff_toks = toks if toks else [0]
            return TurnEncodingPlan(eff_toks, last_message_digest=None, plain_tokens=eff_toks)

        has_venc = vision_encoder is not None
        digests = compute_cumulative_transcript_digests(
            messages, tools=tools, reasoning_effort=reasoning_effort
        )
        last_digest = digests[-1]
        now = float(self._clock())
        matched_idx = -1
        matched_entry: Optional[_TurnCacheEntry] = None

        with self._lock:
            self._evict_expired_and_over_budget_locked(now)
            for idx in range(len(digests) - 1, -1, -1):
                has_non_sys = any(
                    str(m.get("role", "user")) not in ("system", "developer")
                    for m in messages[: idx + 1]
                )
                if not has_non_sys:
                    continue
                hit = self._entries.get(digests[idx])
                if hit is not None:
                    # Never reuse a token-only cache entry if the prefix has encodable images
                    # whose vision_spans were not recorded (e.g. restored from a text-only bundle).
                    if (
                        not hit.vision_spans
                        and _messages_have_encodable_images(messages[: idx + 1], has_vision_encoder=has_venc)
                    ):
                        continue
                    self._entries.move_to_end(digests[idx], last=True)
                    hit.timestamp = now
                    matched_idx = idx
                    matched_entry = hit
                    self.hits += 1
                    self.spliced_tokens_total += int(hit.tokens.shape[0])
                    break
            else:
                self.misses += 1

        if matched_entry is not None and matched_idx >= 0:
            prefix_list: list[int] = _array_to_plain_list(matched_entry.tokens)
            prefix_spans = matched_entry.vision_spans
            if matched_idx == len(messages) - 1:
                return TurnEncodingPlan(
                    prefix_list,
                    last_message_digest=last_digest,
                    vision_spans=prefix_spans,
                    matched_messages=matched_idx + 1,
                    token_array=matched_entry.tokens,
                    plain_tokens=prefix_list,
                )

            suffix_msgs = messages[matched_idx + 1 :]
            if _messages_have_encodable_images(suffix_msgs, has_vision_encoder=has_venc):
                suffix_ids, raw_suffix_spans = _render_multimodal_messages_segment(
                    messages,
                    matched_idx + 1,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    encode_text_fn=_enc_text,
                    vision_encoder=vision_encoder,
                )
                off = len(prefix_list)
                shifted_spans = tuple((s + off, e + off, emb) for s, e, emb in raw_suffix_spans)
            else:
                suffix_str = render_inkling2_suffix_messages(
                    messages, matched_idx + 1, reasoning_effort=reasoning_effort
                )
                suffix_ids = _enc_text(suffix_str) if suffix_str else []
                shifted_spans = ()

            full_ids = prefix_list + suffix_ids
            full_spans = prefix_spans + shifted_spans
            spliced_arr: Optional[np.ndarray] = None
            if full_ids:
                spliced_arr = _to_immutable_token_array(np.asarray(full_ids, dtype=np.int64))
                self.record_prefix_tokens(last_digest, spliced_arr, vision_spans=full_spans)
            eff_full = full_ids if full_ids else [0]
            return TurnEncodingPlan(
                eff_full,
                last_message_digest=last_digest,
                vision_spans=full_spans,
                matched_messages=matched_idx + 1,
                token_array=spliced_arr,
                plain_tokens=eff_full,
            )

        if _messages_have_encodable_images(messages, has_vision_encoder=has_venc):
            full_ids, full_spans = _render_multimodal_messages_segment(
                messages,
                0,
                tools=tools,
                reasoning_effort=reasoning_effort,
                encode_text_fn=_enc_text,
                vision_encoder=vision_encoder,
            )
        else:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            full_ids = _enc_text(prompt_str)
            full_spans = ()

        cold_arr: Optional[np.ndarray] = None
        if full_ids:
            # A tokenizer returns integers. Bulk conversion avoids a Python type
            # check per ID while HTTP is serving other streams. External cache
            # insertions still validate arbitrary sequences, including booleans.
            cold_arr = _to_immutable_token_array(np.asarray(full_ids, dtype=np.int64))
            if any(str(m.get("role", "user")) not in ("system", "developer") for m in messages):
                self.record_prefix_tokens(last_digest, cold_arr, vision_spans=full_spans)
        eff_cold = full_ids if full_ids else [0]
        return TurnEncodingPlan(
            eff_cold,
            last_message_digest=last_digest,
            vision_spans=full_spans,
            matched_messages=0,
            token_array=cold_arr,
            plain_tokens=eff_cold,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_tokens": self._total_tokens,
                "max_total_tokens": self.max_total_tokens,
                "token_bytes": sum(e.tokens.nbytes for e in self._entries.values()),
                "evictions": self.evictions,
                "hits": self.hits,
                "misses": self.misses,
                "spliced_tokens_total": self.spliced_tokens_total,
            }


# ---------------------------------------------------------------------------
# 2. Zero-Decode-Stall Asynchronous Turn Parker (`AsyncTurnParker`)
# ---------------------------------------------------------------------------
@dataclass
class PendingTurnParkJob:
    session_id: str
    slot_id: int
    token_ids: list[int]
    page_table: list[int]
    cached_page_hashes: list[bytes]
    device_boundary_tuple: tuple[Any, ...]
    device_tail_tuple: Optional[tuple[Any, ...]]
    tail_phys_page: Optional[int]
    submitted_at: float
    host_mirror_pages: tuple[tuple[int, Any], ...] = ()


class AsyncTurnParker:
    """Off-loads `close_session()` D2H snapshot materialization & prefix-cache commit off the TPU thread."""

    def __init__(
        self,
        materialize_and_commit_fn: Callable[[PendingTurnParkJob], tuple[int, list[int]]],
        *,
        on_error_release_pages_fn: Optional[Callable[[list[bytes]], None]] = None,
    ) -> None:
        self._commit_fn = materialize_and_commit_fn
        self._on_error_release_pages_fn = on_error_release_pages_fn
        self._q: "queue.Queue[Optional[PendingTurnParkJob]]" = queue.Queue()
        self._reclaimed: "deque[tuple[int, list[int]]]" = deque()
        self._reclaimed_hashes: "deque[bytes]" = deque()
        self._reclaim_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending_count: int = 0
        self._completed_count: int = 0
        self._errors: int = 0
        self._closed: bool = False
        self._next_job_id: int = 0
        self._inflight_jobs: dict[int, PendingTurnParkJob] = {}
        self._worker = threading.Thread(
            target=self._worker_loop, name="tpu-async-turn-parker", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _kick_async_d2h(tree: Any) -> None:
        if tree is None:
            return
        if isinstance(tree, (tuple, list)):
            for item in tree:
                AsyncTurnParker._kick_async_d2h(item)
            return
        fn = getattr(tree, "copy_to_host_async", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    @property
    def completed_seq(self) -> int:
        return self._completed_count

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._pending_count

    def submit(self, job: PendingTurnParkJob) -> None:
        self._kick_async_d2h(job.device_boundary_tuple)
        self._kick_async_d2h(job.device_tail_tuple)
        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncTurnParker is closed")
            self._next_job_id += 1
            job_id = self._next_job_id
            self._inflight_jobs[job_id] = job
            self._pending_count += 1
        self._q.put((job_id, job))  # type: ignore[arg-type]

    @staticmethod
    def _job_could_match(
        job: PendingTurnParkJob,
        prompt_tokens: Sequence[int],
        page_size: int = 1024,
    ) -> bool:
        """O(1) check whether an in-flight parked turn could supply cached prefix tokens for `prompt_tokens`."""
        n_p = len(prompt_tokens)
        j_toks = job.token_ids
        n_j = len(j_toks)
        if n_p <= 1 or n_j <= 0:
            return False
        base = len(job.cached_page_hashes) * max(1, int(page_size))
        if n_p <= base:
            return False
        head_n = min(32, n_p, n_j)
        for i in range(head_n):
            if int(prompt_tokens[i]) != int(j_toks[i]):
                return False
        if n_p >= n_j:
            tail_start = max(0, n_j - 32)
            for i in range(tail_start, n_j):
                if int(prompt_tokens[i]) != int(j_toks[i]):
                    return False
        if base < n_j:
            chk_n = min(16, n_p - base, n_j - base)
            for i in range(chk_n):
                if int(prompt_tokens[base + i]) != int(j_toks[base + i]):
                    return False
        return True

    def wait_if_matching(
        self,
        prompt_tokens: Sequence[int],
        *,
        page_size: int = 1024,
        timeout_s: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> bool:
        eff_timeout = timeout_s if timeout_s is not None else timeout
        if eff_timeout is not None and float(eff_timeout) < 0.0:
            raise ValueError(f"timeout_s must be >= 0, got {eff_timeout}")
        deadline = (time.monotonic() + float(eff_timeout)) if eff_timeout is not None else None
        with self._cond:
            target_ids = [
                jid
                for jid, job in self._inflight_jobs.items()
                if self._job_could_match(job, prompt_tokens, page_size=page_size)
            ]
            if not target_ids:
                return False
            while not self._closed and any(jid in self._inflight_jobs for jid in target_ids):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                else:
                    rem = None
                self._cond.wait(timeout=rem)
            return not any(jid in self._inflight_jobs for jid in target_ids)

    def drain_reclaimed(self) -> tuple[list[int], list[int]]:
        slots: list[int] = []
        pages: list[int] = []
        with self._reclaim_lock:
            while self._reclaimed:
                s_id, p_list = self._reclaimed.popleft()
                slots.append(s_id)
                pages.extend(p_list)
        return slots, pages

    def drain_reclaimed_hashes(self) -> list[bytes]:
        hashes: list[bytes] = []
        with self._reclaim_lock:
            while self._reclaimed_hashes:
                hashes.append(self._reclaimed_hashes.popleft())
        return hashes

    def flush(self, timeout: Optional[float] = None) -> bool:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            while self._pending_count > 0 and not self._closed:
                rem = (deadline - time.monotonic()) if deadline is not None else None
                if rem is not None and rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return self._pending_count == 0

    def close(self, timeout: float = 5.0) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._q.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "pending": self._pending_count,
                "completed": self._completed_count,
                "errors": self._errors,
            }

    def _worker_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                with self._cond:
                    self._cond.notify_all()
                break
            job_id, job = item  # type: ignore[misc]
            try:
                slot_id, freed_pages = self._commit_fn(job)
                with self._reclaim_lock:
                    self._reclaimed.append((slot_id, freed_pages))
            except Exception as exc:
                print(
                    f"[async_turn_parker] commit failed for {job.session_id}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                n_cached = len(job.cached_page_hashes)
                cached_phys = set(job.page_table[:n_cached])
                fallback_pages = list(job.page_table[n_cached:])
                if (
                    job.tail_phys_page is not None
                    and job.tail_phys_page not in fallback_pages
                    and job.tail_phys_page not in cached_phys
                ):
                    fallback_pages.append(job.tail_phys_page)
                hashes_to_enqueue = list(job.cached_page_hashes)
                if hashes_to_enqueue and self._on_error_release_pages_fn is not None:
                    try:
                        self._on_error_release_pages_fn(hashes_to_enqueue)
                        hashes_to_enqueue = []
                    except Exception as rel_exc:
                        print(
                            f"[async_turn_parker] error-path release_pages failed for {job.session_id}: "
                            f"{type(rel_exc).__name__}: {rel_exc}",
                            file=sys.stderr,
                        )
                with self._reclaim_lock:
                    self._reclaimed.append((job.slot_id, fallback_pages))
                    if hashes_to_enqueue:
                        self._reclaimed_hashes.extend(hashes_to_enqueue)
                with self._cond:
                    self._errors += 1
            finally:
                del item, job
                with self._cond:
                    self._inflight_jobs.pop(job_id, None)
                    self._pending_count -= 1
                    self._completed_count += 1
                    self._cond.notify_all()


__all__ = [
    "AsyncTurnParker",
    "PendingTurnParkJob",
    "TurnEncodingPlan",
    "TurnTranscriptTokenCache",
    "_msg_canonical_bytes",
    "canonical_message_digest",
    "canonical_tools_digest",
    "compute_cumulative_transcript_digests",
    "render_inkling2_suffix_messages",
]
