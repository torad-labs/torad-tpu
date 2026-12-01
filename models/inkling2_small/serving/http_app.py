"""Production Direct-GGUF v3 HTTP Server & Continuous-Batching Scheduler for 4-Chip TPU v5p-8.

Used by both `torad-tpu-serve` (source-free ELF binary) when given a `.gguf` file or HTTPS URL
for `--model` and by `scripts/serve.py`.

Endpoints:
  - `GET  /health`              (liveness, HBM usage, model ID, DSpark status)
  - `GET  /metrics`             (prefill/decode counters, DSpark avg accepted tokens/step)
  - `GET  /v1/models`           (OpenAI model discovery)
  - `POST /v1/chat/completions` (OpenAI JSON + SSE with native `reasoning_content`, `content`,
                                 `tool_calls`, `reasoning_effort`)
  - `POST /v1/messages`         (Anthropic Messages JSON + SSE with `thinking`, `text`, `tool_use`)
"""

import asyncio
from collections import deque
from dataclasses import dataclass, field
import hmac
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, AsyncIterator, Optional, Sequence, Tuple
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.chat_format import (
    END_SAMPLING,
    ENDOFTEXT,
    Inkling2StreamParser,
    render_inkling2_prompt,
)
from models.inkling2_small.serving.scheduler import (
    AsyncLiveTPUv3Scheduler,
    IncrementalTokenizerDecoder,
    _ActiveDecode,
    _PendingRequest,
    _PrefillJob,
    aget_stream_item,
    recommend_global_kv_pages,
    resolve_stop_token_ids,
)
from models.inkling2_small.serving.turn_continuity import TurnTranscriptTokenCache

V3_DIRECT_GGUF_KV_MODES: Tuple[str, ...] = ("int8", "int4", "hybrid_int4")
# Thinking Machines' official recommended sampling for Inkling 2 Small (agentic non-greedy default)
V3_DEFAULT_TEMPERATURE: float = 1.0
V3_DEFAULT_TOP_P: float = 1.0

# Zero-bubble off-thread detokenizing scheduler (`AsyncLiveTPUv3Scheduler`) is now the default
# `LiveTPUv3Scheduler`, preserving 100% drop-in API & subclass compatibility (`_emit_token`, etc.).
LiveTPUv3Scheduler = AsyncLiveTPUv3Scheduler


# ---------------------------------------------------------------------------
# Anthropic <-> Inkling 2 Message Conversion Helpers
# ---------------------------------------------------------------------------
def _anthropic_to_openai_messages(body: dict[str, Any]) -> Tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], Optional[str]]:
    """Convert an Anthropic `/v1/messages` request body into OpenAI-style messages, tools & effort."""
    out_msgs: list[dict[str, Any]] = []
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        out_msgs.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        parts = [str(b.get("text", "")) for b in sys_raw if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            out_msgs.append({"role": "system", "content": "\n".join(parts)})

    for m in body.get("messages") or []:
        role = str(m.get("role", "user"))
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out_msgs.append({"role": role, "content": ""})
            continue

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text", "")))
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
                    res_c = "\n".join(
                        str(x.get("text", "")) for x in res_c if isinstance(x, dict) and x.get("type") == "text"
                    )
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": str(res_c),
                    }
                )
        if tool_results and role == "user":
            out_msgs.extend(tool_results)
            if text_parts:
                out_msgs.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            msg_d: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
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

    effort: Optional[str] = None
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = str(thinking.get("type", "")).lower()
        if ttype == "disabled":
            effort = "none"
        elif thinking.get("effort"):
            effort = str(thinking["effort"])
        elif ttype in ("enabled", "adaptive"):
            budget = int(thinking.get("budget_tokens") or 0)
            if budget <= 0:
                effort = "high"
            elif budget <= 2048:
                effort = "low"
            elif budget <= 8192:
                effort = "medium"
            elif budget <= 24576:
                effort = "high"
            else:
                effort = "max"
    if body.get("reasoning_effort"):
        effort = str(body["reasoning_effort"])

    return out_msgs, tools_out, effort


def _check_api_key(request: Request, expected_api_key: Optional[str]) -> Optional[JSONResponse]:
    if not expected_api_key:
        return None
    presented: Optional[str] = None
    auth_hdr = request.headers.get("authorization")
    if auth_hdr:
        parts = auth_hdr.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()
    if presented is None:
        x_key = request.headers.get("x-api-key")
        if x_key:
            presented = x_key.strip()
    if presented is None or not hmac.compare_digest(presented, expected_api_key):
        return JSONResponse(
            status_code=401,
            content={"error": {"type": "authentication_error", "message": "Invalid or missing API key."}},
        )
    return None


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# FastAPI App (OpenAI + Anthropic + Health/Metrics)
# ---------------------------------------------------------------------------
def build_v3_app(
    scheduler: LiveTPUv3Scheduler,
    tokenizer: Any,
    *,
    model_id: str,
    max_context: int,
    api_key: Optional[str] = None,
    boot_bench: Optional[dict[str, Any]] = None,
    default_temperature: float = V3_DEFAULT_TEMPERATURE,
    default_top_p: float = V3_DEFAULT_TOP_P,
) -> FastAPI:
    app = FastAPI(title="torad-tpu-serve v3 (Direct-GGUF 4-Chip TPU v5p-8)")

    @app.get("/health")
    async def health():
        eng = scheduler.engine
        try:
            m_stats = eng.devices[0].memory_stats() or {}
            m_gib = m_stats.get("bytes_in_use", 0) / 1024**3
        except Exception:
            m_gib = 0.0
        return {
            "status": "ok",
            "mode": "tpu_v5p_direct_gguf_v3",
            "model_id": model_id,
            "num_chips": eng.num_chips,
            "dspark_enabled": scheduler.use_dspark,
            "stochastic_dspark": bool(getattr(eng, "supports_stochastic_dspark", False)),
            "default_temperature": default_temperature,
            "default_top_p": default_top_p,
            "active_decode_sessions": len(scheduler._active),
            "prefilling_sessions": len(scheduler._prefilling),
            "pending_requests": len(scheduler._pending),
            "scheduler_alive": scheduler._thread.is_alive(),
            "max_context": max_context,
            "chip0_hbm_gib": round(m_gib, 2),
        }

    turn_token_cache = TurnTranscriptTokenCache()
    _end_sampling_tid: Optional[int] = None
    _vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(_vocab_fn):
        try:
            _voc = _vocab_fn()
            if isinstance(_voc, dict) and END_SAMPLING in _voc:
                _end_sampling_tid = int(_voc[END_SAMPLING])
        except Exception:
            _end_sampling_tid = None

    @app.get("/metrics")
    async def metrics():
        eng = scheduler.engine
        avg_acc = (eng.dspark_accepted_total / eng.dspark_steps) if eng.dspark_steps > 0 else 0.0
        pc_stats = eng.prefix_cache_stats() if hasattr(eng, "prefix_cache_stats") else {"enabled": False}
        return {
            "model_id": model_id,
            "total_prefill_tokens": eng.total_prefill_tokens,
            "total_decode_tokens": eng.total_decode_tokens,
            "dspark_steps": eng.dspark_steps,
            "dspark_avg_accepted_per_step": round(avg_acc, 3),
            "prefix_cache": pc_stats,
            "turn_token_cache": turn_token_cache.stats(),
            "active_decode_sessions": len(scheduler._active),
            "prefilling_sessions": len(scheduler._prefilling),
            "pending_requests": len(scheduler._pending),
            "boot_benchmark": boot_bench or {},
        }

    @app.get("/v1/models")
    async def list_models(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "torad-labs",
                    "context_window": max_context,
                }
            ],
        }

    sse_heartbeat_s = float(os.environ.get("TORAD_TPU_SSE_HEARTBEAT_S", "15.0"))

    async def _parse_json_body(
        request: Request, *, anthropic: bool = False
    ) -> tuple[Optional[dict[str, Any]], Optional[JSONResponse]]:
        try:
            body = await request.json()
        except Exception as exc:
            err = (
                {"error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}}
                if anthropic
                else {"error": {"message": f"Invalid JSON body: {exc}"}}
            )
            return None, JSONResponse(status_code=400, content=err)
        if not isinstance(body, dict):
            err = (
                {"error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}}
                if anthropic
                else {"error": {"message": "Request body must be a JSON object"}}
            )
            return None, JSONResponse(status_code=400, content=err)
        return body, None

    def _scheduler_is_alive() -> bool:
        th = getattr(scheduler, "_thread", None)
        return True if th is None else bool(th.is_alive())

    def _render_and_encode(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
    ) -> list[int]:
        if _end_sampling_tid is not None:
            return turn_token_cache.encode_with_continuity(
                tokenizer, messages, tools=tools, reasoning_effort=reasoning_effort
            )
        prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
        toks = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        return list(toks) if toks else [0]

    def _maybe_record_turn_tokens(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        prompt_tokens: list[int],
        reason_parts: list[str],
        content_parts: list[str],
        tool_calls: list[dict[str, Any]],
        finish_reason: str,
        gen_before_eos: Any,
        stopped_tid: Any = None,
    ) -> None:
        if (
            _end_sampling_tid is None
            or gen_before_eos is None
            or finish_reason not in ("stop", "tool_calls")
            or (stopped_tid is not None and int(stopped_tid) != _end_sampling_tid)
        ):
            return
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
        }
        if reason_parts:
            assistant_msg["reasoning_content"] = "".join(reason_parts)
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
            ]
        turn_token_cache.record_completed_turn(
            messages,
            assistant_msg,
            prompt_tokens,
            gen_before_eos,
            _end_sampling_tid,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        messages = body.get("messages") or []
        tools = body.get("tools")
        reasoning_effort = body.get("reasoning_effort") or (body.get("thinking") or {}).get("effort")
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        temperature = float(
            body["temperature"] if body.get("temperature") is not None else default_temperature
        )
        top_p = float(body["top_p"] if body.get("top_p") is not None else default_top_p)
        raw_stop = body.get("stop")
        stop_strings = (
            (raw_stop,)
            if isinstance(raw_stop, str)
            else tuple(str(s) for s in raw_stop)
            if isinstance(raw_stop, list)
            else ()
        )

        # Offload large prompt rendering + BPE encoding off the asyncio event loop so 294K prompts
        # never stall concurrent SSE token streams under 20-30 active sessions.
        prompt_tokens = await asyncio.to_thread(_render_and_encode, messages, tools, reasoning_effort)
        if len(prompt_tokens) >= max_context:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "message": f"prompt is too long: {len(prompt_tokens)} tokens >= {max_context} maximum",
                    }
                },
            )

        loop = asyncio.get_running_loop()
        cancel_ev = threading.Event()
        tenant_id = (
            request.headers.get("x-tenant-id")
            or str(body.get("user") or "")
            or str((body.get("metadata") or {}).get("user_id") or "")
            or "default"
        )
        req_id, out_q = scheduler.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            cancelled=cancel_ev,
            tenant_id=tenant_id,
        )
        created = int(time.time())

        if stream:
            async def _sse_gen() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                s_reason: list[str] = []
                s_content: list[str] = []
                s_tcs: list[dict[str, Any]] = []
                try:
                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                yield f"data: {json.dumps({'error': {'message': 'Scheduler thread stopped unexpectedly'}})}\n\n".encode("utf-8")
                                break
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None:
                            break
                        if "error" in item:
                            yield f"data: {json.dumps({'error': {'message': item['error']}})}\n\n".encode("utf-8")
                            break
                        if item.get("done"):
                            _maybe_record_turn_tokens(
                                messages,
                                tools,
                                reasoning_effort,
                                prompt_tokens,
                                s_reason,
                                s_content,
                                s_tcs,
                                item["finish_reason"],
                                item.get("generated_tokens_before_eos"),
                                item.get("stopped_token_id"),
                            )
                            cached_n = int(item.get("cached_tokens", 0))
                            fin = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": item["prompt_tokens"],
                                    "completion_tokens": item["completion_tokens"],
                                    "total_tokens": item["prompt_tokens"] + item["completion_tokens"],
                                    "prompt_tokens_details": {"cached_tokens": cached_n},
                                },
                            }
                            yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n".encode("utf-8")
                            continue
                        if item.get("tool_calls"):
                            s_tcs.extend(item["tool_calls"])
                        delta_obj: dict[str, Any] = {}
                        if item.get("reasoning"):
                            s_reason.append(item["reasoning"])
                            delta_obj["reasoning_content"] = item["reasoning"]
                        if item.get("content"):
                            s_content.append(item["content"])
                            delta_obj["content"] = item["content"]
                        stream_tcs = item.get("tool_call_deltas")
                        if stream_tcs:
                            delta_obj["tool_calls"] = stream_tcs
                        elif "tool_call_deltas" not in item and item.get("tool_calls"):
                            delta_obj["tool_calls"] = item["tool_calls"]
                        if delta_obj:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                finally:
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    cancel_ev.set()

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish_reason = "stop"
        prompt_n = len(prompt_tokens)
        cached_n = 0
        comp_n = 0
        gen_before_eos: Any = None
        while True:
            item = await aget_stream_item(out_q, loop)
            if item is None:
                break
            if "error" in item:
                return JSONResponse(status_code=500, content={"error": {"message": item["error"]}})
            if item.get("done"):
                finish_reason = item["finish_reason"]
                prompt_n = item["prompt_tokens"]
                cached_n = int(item.get("cached_tokens", 0))
                comp_n = item["completion_tokens"]
                gen_before_eos = item.get("generated_tokens_before_eos")
                stopped_tid_c = item.get("stopped_token_id")
                continue
            if item.get("reasoning"):
                reason_parts.append(item["reasoning"])
            if item.get("content"):
                content_parts.append(item["content"])
            if item.get("tool_calls"):
                tool_calls.extend(item["tool_calls"])

        _maybe_record_turn_tokens(
            messages,
            tools,
            reasoning_effort,
            prompt_tokens,
            reason_parts,
            content_parts,
            tool_calls,
            finish_reason,
            gen_before_eos,
            stopped_tid_c if "stopped_tid_c" in locals() else None,
        )

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
        }
        if reason_parts:
            msg["reasoning_content"] = "".join(reason_parts)
        if tool_calls:
            msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {"cached_tokens": cached_n},
            },
        }

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        messages, tools, reasoning_effort = _anthropic_to_openai_messages(body)
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 4096)
        temperature = float(
            body["temperature"] if body.get("temperature") is not None else default_temperature
        )
        top_p = float(body["top_p"] if body.get("top_p") is not None else default_top_p)
        raw_stop = body.get("stop_sequences")
        stop_strings = tuple(str(s) for s in raw_stop) if isinstance(raw_stop, list) else ()

        prompt_tokens = await asyncio.to_thread(_render_and_encode, messages, tools, reasoning_effort)
        if len(prompt_tokens) >= max_context:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"prompt is too long: {len(prompt_tokens)} tokens >= {max_context} maximum",
                    }
                },
            )

        loop = asyncio.get_running_loop()
        cancel_ev = threading.Event()
        tenant_id = (
            request.headers.get("x-tenant-id")
            or str(body.get("user") or "")
            or str((body.get("metadata") or {}).get("user_id") or "")
            or "default"
        )
        req_id, out_q = scheduler.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            cancelled=cancel_ev,
            tenant_id=tenant_id,
        )
        msg_id = f"msg_{req_id}"

        if stream:
            async def _anth_sse() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                try:
                    yield _sse_event(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model_id,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": len(prompt_tokens), "output_tokens": 0},
                            },
                        },
                    )
                    blk_idx = -1
                    cur_type: Optional[str] = None
                    open_tool_indices: dict[int, int] = {}
                    s_reason_a: list[str] = []
                    s_content_a: list[str] = []
                    s_tcs_a: list[dict[str, Any]] = []
                    stop_reason = "end_turn"
                    comp_n = 0

                    def _close_open() -> Optional[bytes]:
                        nonlocal cur_type
                        if cur_type is None:
                            return None
                        cur_type = None
                        return _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                yield _sse_event(
                                    "error",
                                    {"type": "error", "error": {"type": "api_error", "message": "Scheduler thread stopped unexpectedly"}},
                                )
                                break
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None:
                            break
                        if "error" in item:
                            yield _sse_event("error", {"type": "error", "error": {"type": "api_error", "message": item["error"]}})
                            break
                        if item.get("done"):
                            fr = item["finish_reason"]
                            _maybe_record_turn_tokens(
                                messages,
                                tools,
                                reasoning_effort,
                                prompt_tokens,
                                s_reason_a,
                                s_content_a,
                                s_tcs_a,
                                fr,
                                item.get("generated_tokens_before_eos"),
                                item.get("stopped_token_id"),
                            )
                            stop_reason = "tool_use" if fr == "tool_calls" else ("max_tokens" if fr == "length" else "end_turn")
                            comp_n = int(item["completion_tokens"])
                            continue
                        if item.get("reasoning"):
                            s_reason_a.append(item["reasoning"])
                            if cur_type != "thinking":
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "thinking"
                                yield _sse_event(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}},
                                )
                            yield _sse_event(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": item["reasoning"]}},
                            )
                        if item.get("content"):
                            s_content_a.append(item["content"])
                            if cur_type != "text":
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "text"
                                yield _sse_event(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}},
                                )
                            yield _sse_event(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": item["content"]}},
                            )
                        # Stream tool_use blocks incrementally token-by-token (fixes 15-25s silent pause on large tool calls!)
                        for tcd in item.get("tool_call_deltas") or []:
                            t_idx = int(tcd.get("index", 0))
                            fn_d = tcd.get("function") or {}
                            if t_idx not in open_tool_indices:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "tool_use"
                                open_tool_indices[t_idx] = blk_idx
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tcd.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn_d.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                            arg_piece = fn_d.get("arguments", "")
                            if arg_piece:
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": open_tool_indices[t_idx],
                                        "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                                    },
                                )
                        for tc in item.get("tool_calls") or []:
                            s_tcs_a.append(tc)
                            t_idx = int(tc.get("index", -1))
                            if t_idx in open_tool_indices:
                                open_tool_indices.pop(t_idx, None)
                                c = _close_open()
                                if c:
                                    yield c
                            else:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                fn = tc.get("function") or {}
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": blk_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments", "{}")},
                                    },
                                )
                                yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

                    c = _close_open()
                    if c:
                        yield c
                    yield _sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": comp_n},
                        },
                    )
                    yield _sse_event("message_stop", {"type": "message_stop"})
                finally:
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    cancel_ev.set()

            return StreamingResponse(_anth_sse(), media_type="text/event-stream")

        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish_reason = "stop"
        prompt_n = len(prompt_tokens)
        comp_n = 0
        gen_before_eos_a: Any = None
        while True:
            item = await aget_stream_item(out_q, loop)
            if item is None:
                break
            if "error" in item:
                return JSONResponse(status_code=500, content={"error": {"type": "api_error", "message": item["error"]}})
            if item.get("done"):
                finish_reason = item["finish_reason"]
                prompt_n = item["prompt_tokens"]
                comp_n = item["completion_tokens"]
                gen_before_eos_a = item.get("generated_tokens_before_eos")
                stopped_tid_a = item.get("stopped_token_id")
                continue
            if item.get("reasoning"):
                reason_parts.append(item["reasoning"])
            if item.get("content"):
                content_parts.append(item["content"])
            if item.get("tool_calls"):
                tool_calls.extend(item["tool_calls"])

        _maybe_record_turn_tokens(
            messages,
            tools,
            reasoning_effort,
            prompt_tokens,
            reason_parts,
            content_parts,
            tool_calls,
            finish_reason,
            gen_before_eos_a,
            stopped_tid_a if "stopped_tid_a" in locals() else None,
        )

        blocks: list[dict[str, Any]] = []
        if reason_parts:
            blocks.append({"type": "thinking", "thinking": "".join(reason_parts)})
        if content_parts:
            blocks.append({"type": "text", "text": "".join(content_parts)})
        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if not raw_args:
                inp_obj: dict[str, Any] = {}
            else:
                try:
                    parsed_inp = json.loads(raw_args)
                    inp_obj = parsed_inp if isinstance(parsed_inp, dict) else {"value": parsed_inp}
                except Exception:
                    inp_obj = {"_raw_arguments": str(raw_args)}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": fn.get("name", ""),
                    "input": inp_obj,
                }
            )
        stop_reason = (
            "tool_use" if finish_reason == "tool_calls"
            else ("max_tokens" if finish_reason == "length" else "end_turn")
        )
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": prompt_n, "output_tokens": comp_n},
        }

    return app


def run_v3_gguf_server(
    *,
    model_source: str,
    tokenizer_source: Optional[str],
    dspark_source: Optional[str],
    host: str,
    port: int,
    model_id: str,
    max_context: int,
    max_batch_size: int,
    global_kv_pages: int,
    kv_mode: str,
    api_key: Optional[str],
    log_level: str,
    draft_depth: int = 7,
    idle_offload_ttl_s: float = 1800.0,
    host_kv_gb: float = 128.0,
    system_prefix_file: Optional[str] = None,
    quest_topk_pages: int = 0,
    export_checkpoint: Optional[str] = None,
) -> int:
    """Boot the direct-GGUF 4-chip TPU v5p-8 v3 engine directly from a local `.gguf` or HTTPS URL."""
    if kv_mode not in V3_DIRECT_GGUF_KV_MODES:
        raise ValueError(
            f"Unsupported --kv-mode={kv_mode!r} for direct-GGUF v3 serving; "
            f"supported modes are {V3_DIRECT_GGUF_KV_MODES}."
        )
    if draft_depth < 0 or draft_depth > 15:
        raise ValueError(f"--draft-depth must be in [0, 15], got {draft_depth}")

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()

    import jax
    import jax.numpy as jnp

    compile_cache_raw = os.environ.get(
        "TORAD_TPU_COMPILE_CACHE_DIR", str(Path.home() / ".cache" / "torad-tpu-jax-cache")
    ).strip()
    if compile_cache_raw and compile_cache_raw.lower() != "none":
        compile_cache_path = Path(compile_cache_raw).expanduser()
        compile_cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(compile_cache_path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    from tokenizers import Tokenizer
    import uvicorn

    from models.inkling2_small.loader.gguf_stream_loader import (
        TOKENIZER_JSON_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        maybe_restore_compile_cache_from_checkpoint,
        save_sharded_checkpoint,
        upload_compile_cache_to_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine

    cache_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if is_sharded_checkpoint_source(model_source):
        if compile_cache_raw and compile_cache_raw.lower() != "none":
            maybe_restore_compile_cache_from_checkpoint(model_source, Path(compile_cache_raw).expanduser())
        weights, dspark_w, ckpt_tok_path, _ = load_sharded_checkpoint(
            model_source,
            load_dspark=(draft_depth > 0),
            tokenizer_dst=(None if tokenizer_source else (cache_dir / "tokenizer.json")),
        )
        if dspark_source and dspark_w is None and draft_depth > 0:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if tokenizer_source:
            tok_src = tokenizer_source
            if tok_src.startswith(("http://", "https://", "gs://")):
                tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
            else:
                tok_path = Path(tok_src)
                if not tok_path.is_file():
                    raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        elif ckpt_tok_path is not None:
            tok_path = ckpt_tok_path
        else:
            tok_path = download_file_parallel(TOKENIZER_JSON_URL, cache_dir / "tokenizer.json", max_workers=8)
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tok_src = tokenizer_source or TOKENIZER_JSON_URL
        if tok_src.startswith(("http://", "https://", "gs://")):
            tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
        else:
            tok_path = Path(tok_src)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))

        weights = stream_load_inkling2_v3(model_source)
        dspark_w = None
        if dspark_source:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if export_checkpoint:
            save_sharded_checkpoint(
                weights,
                export_checkpoint,
                dspark_weights=dspark_w,
                tokenizer_path=tok_path,
                source_main=model_source,
                source_dspark=dspark_source,
            )

    kv_dt = jnp.int4 if kv_mode in ("int4", "hybrid_int4") else jnp.int8
    if global_kv_pages <= 0 or global_kv_pages == 1280:
        global_kv_pages = recommend_global_kv_pages(
            jax.devices(),
            max_slots=max_batch_size,
            has_dspark=(dspark_w is not None),
            kv_dtype_bytes=(0.5 if kv_mode in ("int4", "hybrid_int4") else 1.0),
            fallback_pages=max(1280, int(global_kv_pages)),
            include_hybrid_near_ring=(kv_mode == "hybrid_int4"),
        )
    engine = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=max_context,
        max_slots=max_batch_size,
        global_kv_pages=global_kv_pages,
        global_kv_dtype=kv_dt,
        global_kv_mode=kv_mode,
        draft_depth=draft_depth,
        idle_offload_ttl_s=(idle_offload_ttl_s if idle_offload_ttl_s > 0 else None),
        host_kv_budget_bytes=max(0, int(float(host_kv_gb) * (1024**3))),
        stop_token_ids=tuple(sorted(resolve_stop_token_ids(tokenizer))),
        quest_top_k_pages=(quest_topk_pages if quest_topk_pages > 0 else None),
    )
    engine.warmup_shapes(
        decode_batches=tuple(b for b in (1, 2, 4, 8, 16, 24, 32) if b <= max_batch_size),
        include_stochastic=True,
        include_top_p=True,
        include_greedy=True,
        include_shared_prefix=True,
    )
    if export_checkpoint and compile_cache_raw and compile_cache_raw.lower() != "none":
        import threading
        _cdir = Path(compile_cache_raw).expanduser()
        _exp = export_checkpoint
        threading.Thread(
            target=lambda: upload_compile_cache_to_checkpoint(_cdir, _exp),
            name="upload-compile-cache",
            daemon=True,
        ).start()
    if system_prefix_file:
        sys_txt = Path(system_prefix_file).read_text(encoding="utf-8")
        if sys_txt:
            sys_prompt_str = render_inkling2_prompt([{"role": "system", "content": sys_txt}])
            sys_toks = list(tokenizer.encode(sys_prompt_str, add_special_tokens=False).ids)
            if sys_toks:
                engine.pin_system_prompt_tokens(sys_toks, name="system")
    scheduler = LiveTPUv3Scheduler(
        engine,
        tokenizer,
        use_dspark=(dspark_w is not None and draft_depth > 0),
        max_batch_size=max_batch_size,
    )
    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id=model_id,
        max_context=max_context,
        api_key=api_key,
    )
    print(
        f"[torad-tpu-serve] Direct-GGUF v3 listening on http://{host}:{port} "
        f"(model_id={model_id}, kv_mode={kv_mode}, dspark={dspark_w is not None and draft_depth > 0}, "
        f"draft_depth={draft_depth}, default_temp={V3_DEFAULT_TEMPERATURE}, default_top_p={V3_DEFAULT_TOP_P})",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port, log_level=log_level)
    return 0


__all__ = [
    "IncrementalTokenizerDecoder",
    "LiveTPUv3Scheduler",
    "V3_DEFAULT_TEMPERATURE",
    "V3_DEFAULT_TOP_P",
    "V3_DIRECT_GGUF_KV_MODES",
    "build_v3_app",
    "run_v3_gguf_server",
]
