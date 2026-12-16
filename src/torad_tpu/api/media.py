# cython: annotation_typing=False
"""Validate media and normalize protocol content before tokenization."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any, Mapping, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import uuid
from torad_tpu.api.anthropic.tokens import collapse_multimodal_parts
from torad_tpu.api.anthropic.citations import extract_pdf_parts_compat
from torad_tpu.models.inkling2_small.chat import fetch_safe_remote_media_bytes


_MAX_REMOTE_IMAGE_BYTES: int = 20 * 1024 * 1024


def _decode_data_uri_payload(uri: str) -> Tuple[str, bytes]:
    comma = uri.find(",")
    if comma < 0:
        raise ValueError("Malformed data URI: missing comma delimiter")
    header = uri[5:comma]
    payload = uri[comma + 1 :]
    parts = [p.strip() for p in header.split(";") if p.strip()]
    media_type = parts[0].lower() if parts and "/" in parts[0] else "application/octet-stream"
    is_b64 = any(p.lower() == "base64" for p in parts)
    if is_b64:
        from torad_tpu.cache.transcript.continuity import decode_strict_base64

        try:
            raw = decode_strict_base64(payload)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 in data URI: {exc}") from exc
    else:
        raw = urllib.parse.unquote_to_bytes(payload)
    return media_type, raw


def _normalize_single_media_part(
    part: dict[str, Any],
    *,
    vision_encoder: Optional[Any],
    non_text_placeholder: str = "[{kind} omitted: TPU vision encoder not loaded yet]",
) -> list[dict[str, Any]]:
    ptype = str(part.get("type", "text"))
    if ptype in ("text", "input_text", "output_text"):
        return [{"type": "text", "text": str(part.get("text", ""))}]
    if ptype == "encoded_image":
        raise ValueError("encoded_image is an internal representation and is not accepted in HTTP requests")
    if ptype == "image_bytes":
        raw_b = part.get("bytes")
        if not isinstance(raw_b, (bytes, bytearray, memoryview)):
            raise ValueError("image_bytes block requires bytes")
        b_val = bytes(raw_b)
        if vision_encoder is None:
            return []
        sha = part.get("sha256") or hashlib.sha256(b_val).hexdigest()
        return [{"type": "image_bytes", "bytes": b_val, "media_type": str(part.get("media_type") or "image/png"), "sha256": sha}]

    if ptype in ("image", "input_image", "image_url"):
        if vision_encoder is None:
            return [{"type": "text", "text": non_text_placeholder.format(kind=ptype)}]
        # Extract URL or source
        url_val: Optional[str] = None
        img_u = part.get("image_url")
        if isinstance(img_u, dict) and isinstance(img_u.get("url"), str):
            url_val = img_u["url"].strip()
        elif isinstance(img_u, str):
            url_val = img_u.strip()
        elif isinstance(part.get("url"), str):
            url_val = part["url"].strip()

        if url_val is not None:
            url_low = url_val.lower()
            if url_low.startswith("data:"):
                mtype, raw = _decode_data_uri_payload(url_val)
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            if url_low.startswith(("http://", "https://")):
                mtype, raw = fetch_safe_remote_media_bytes(
                    url_val, timeout_s=10.0, max_bytes=_MAX_REMOTE_IMAGE_BYTES
                )
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            raise ValueError(f"Unsupported {ptype} URL scheme")

        src = part.get("source")
        if isinstance(src, dict):
            stype = src.get("type")
            if stype == "base64":
                b64_d = src.get("data")
                if not isinstance(b64_d, str) or not b64_d.strip():
                    raise ValueError("image.source.data must be a non-empty base64 string")
                from torad_tpu.cache.transcript.continuity import decode_strict_base64

                try:
                    raw = decode_strict_base64(b64_d)
                except (binascii.Error, ValueError) as exc:
                    raise ValueError(f"Invalid base64 image data: {exc}") from exc
                mtype = str(src.get("media_type") or "image/png").lower()
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            if stype == "url" and isinstance(src.get("url"), str):
                u_s = src["url"].strip()
                u_s_low = u_s.lower()
                if u_s_low.startswith("data:"):
                    mtype, raw = _decode_data_uri_payload(u_s)
                    return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
                if u_s_low.startswith(("http://", "https://")):
                    mtype, raw = fetch_safe_remote_media_bytes(
                        u_s, timeout_s=10.0, max_bytes=_MAX_REMOTE_IMAGE_BYTES
                    )
                    return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
                raise ValueError(f"Unsupported {ptype} source URL scheme")
        if isinstance(part.get("data"), str) and part["data"].strip():
            from torad_tpu.cache.transcript.continuity import decode_strict_base64

            raw = decode_strict_base64(part["data"])
            return [{"type": "image_bytes", "bytes": raw, "media_type": "image/png", "sha256": hashlib.sha256(raw).hexdigest()}]
        raise ValueError(f"Malformed {ptype} content block")

    if ptype in ("file", "input_file", "document"):
        raw_file = part.get("file")
        f_obj: dict[str, Any] = raw_file if isinstance(raw_file, dict) else part
        filename = str(f_obj.get("filename") or part.get("title") or "").strip()
        fdata = f_obj.get("file_data")
        if fdata is None and isinstance(part.get("source"), dict):
            src_d = part["source"]
            if src_d.get("type") == "base64" and isinstance(src_d.get("data"), str):
                m_hint = str(src_d.get("media_type") or "application/pdf")
                fdata = f"data:{m_hint};base64,{src_d['data']}"
            elif src_d.get("type") == "text" and isinstance(src_d.get("data"), str):
                return [{"type": "text", "text": src_d["data"]}]
        if not isinstance(fdata, str) or not fdata.strip():
            if vision_encoder is None:
                return []
            raise ValueError(f"{ptype} block requires file_data")
        s_fd = fdata.strip()
        if s_fd.startswith("data:"):
            mtype, raw = _decode_data_uri_payload(s_fd)
        else:
            try:
                raw = base64.b64decode(s_fd, validate=True)
                mtype = "application/pdf" if raw.startswith(b"%PDF-") else "text/plain"
            except (binascii.Error, ValueError):
                raw = s_fd.encode("utf-8")
                mtype = "text/plain"
        if mtype == "application/pdf" or filename.lower().endswith(".pdf") or raw.startswith(b"%PDF-"):
            pdf_parts = extract_pdf_parts_compat(raw)
            if vision_encoder is None:
                return [p for p in pdf_parts if p.get("type") == "text"]
            return pdf_parts
        return [{"type": "text", "text": raw.decode("utf-8", errors="replace")}]

    return []


_collapse_or_keep_parts = collapse_multimodal_parts


def _expand_multimodal_messages(
    messages: list[dict[str, Any]],
    *,
    vision_encoder: Optional[Any],
) -> list[dict[str, Any]]:
    if not any(isinstance(m.get("content"), list) for m in messages):
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        expanded: list[dict[str, Any]] = []
        for item in c:
            if isinstance(item, str):
                expanded.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                expanded.extend(_normalize_single_media_part(item, vision_encoder=vision_encoder))
        out.append({**m, "content": _collapse_or_keep_parts(expanded)})
    return out


def _anthropic_to_openai_messages(
    body: dict[str, Any],
    *,
    vision_encoder: Optional[Any] = None,
) -> Tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], Optional[str]]:
    """Convert an Anthropic `/v1/messages` request body into OpenAI-style messages, tools & effort."""
    out_msgs: list[dict[str, Any]] = []
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        out_msgs.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        parts = [str(b.get("text", "")) for b in sys_raw if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            out_msgs.append({"role": "system", "content": "\n".join(parts)})
    elif sys_raw is not None and not isinstance(sys_raw, str):
        raise ValueError("system must be a string or list of content blocks")

    for m in body.get("messages") or []:
        role = str(m.get("role", "user"))
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out_msgs.append({"role": role, "content": ""})
            continue

        user_or_asst_parts: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "encoded_image":
                raise ValueError("encoded_image is an internal representation and is not accepted in HTTP requests")
            if btype == "text":
                user_or_asst_parts.append({"type": "text", "text": str(blk.get("text", ""))})
            elif role == "user" and btype in ("image", "image_bytes", "encoded_image", "document"):
                user_or_asst_parts.extend(
                    _normalize_single_media_part(blk, vision_encoder=vision_encoder)
                )
            elif btype == "thinking":
                reasoning_parts.append(str(blk.get("thinking", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif btype == "tool_result":
                res_c = blk.get("content", "")
                if isinstance(res_c, list):
                    tr_parts: list[dict[str, Any]] = []
                    for x in res_c:
                        if not isinstance(x, dict):
                            continue
                        xt = x.get("type")
                        if xt == "text":
                            tr_parts.append({"type": "text", "text": str(x.get("text", ""))})
                        elif xt in ("image", "image_bytes", "encoded_image", "document"):
                            tr_parts.extend(
                                _normalize_single_media_part(x, vision_encoder=vision_encoder)
                            )
                    norm_tr_content: Any = _collapse_or_keep_parts(tr_parts)
                else:
                    norm_tr_content = str(res_c)
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": norm_tr_content,
                    }
                )
        if tool_results and role == "user":
            out_msgs.extend(tool_results)
            if user_or_asst_parts:
                out_msgs.append({"role": "user", "content": _collapse_or_keep_parts(user_or_asst_parts)})
        else:
            msg_d: dict[str, Any] = {"role": role, "content": _collapse_or_keep_parts(user_or_asst_parts)}
            if reasoning_parts:
                msg_d["reasoning_content"] = "\n".join(reasoning_parts)
            if tool_calls:
                msg_d["tool_calls"] = tool_calls
            out_msgs.append(msg_d)

    tools_out: Optional[list[dict[str, Any]]] = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        tools_out = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            tools_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )

    from torad_tpu.models.inkling2_small.chat import (
        coerce_effort_value,
        extract_current_turn_output_config_effort,
        resolve_thinking_effort_from_obj,
    )

    def _msg_or_body_output_config_effort(container: Any) -> Any:
        if not isinstance(container, Mapping):
            return None
        oc = container.get("output_config")
        if oc is None:
            return None
        if not isinstance(oc, Mapping):
            raise ValueError("output_config must be an object")
        return coerce_effort_value(oc.get("effort"))

    thinking = body.get("thinking")
    effort: Any = resolve_thinking_effort_from_obj(thinking) if isinstance(thinking, Mapping) else None

    msg_effort = extract_current_turn_output_config_effort(body.get("messages"))
    top_oc_effort = _msg_or_body_output_config_effort(body)

    if msg_effort is not None:
        effort = msg_effort
    elif body.get("reasoning_effort") is not None:
        effort = coerce_effort_value(body["reasoning_effort"])
    elif top_oc_effort is not None and effort != "none":
        effort = top_oc_effort

    return out_msgs, tools_out, effort
