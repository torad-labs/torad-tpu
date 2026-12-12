# cython: annotation_typing=False
"""HTTP authentication, disconnects, bounded request bodies and error responses."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import logging
import os
import sys
from typing import Any, Callable, Optional, Tuple
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from torad_tpu.observability.tracing import GenAITracePropagatorAndRecorderV3


async def _wait_client_disconnect(receive: Callable[[], Any]) -> None:
    """Return once the ASGI server reports that the client went away."""
    while (await receive()).get("type") != "http.disconnect":
        pass


_CLIENT_GONE = object()


async def _run_until_client_disconnect(work: Any, request: Any) -> Any:
    """Await `work`, or cancel it and return `_CLIENT_GONE` if the client disconnects first.

    Only for responses that are sent whole at the end: a streaming response owns
    `receive` once it starts and watches for the disconnect itself.
    """
    receive = getattr(request, "receive", None)
    if not callable(receive):
        return await work
    work_task = asyncio.ensure_future(work)
    gone_task = asyncio.ensure_future(_wait_client_disconnect(receive))
    try:
        done, _ = await asyncio.wait({work_task, gone_task}, return_when=asyncio.FIRST_COMPLETED)
        if work_task in done:
            return work_task.result()
        return _CLIENT_GONE
    finally:
        for task in (work_task, gone_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(work_task, gone_task, return_exceptions=True)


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
    if presented is None or not hmac.compare_digest(
        presented.encode("utf-8", errors="surrogatepass"),
        expected_api_key.encode("utf-8", errors="surrogatepass"),
    ):
        return JSONResponse(
            status_code=401,
            content={"error": {"type": "authentication_error", "message": "Invalid or missing API key."}},
        )
    return None


def _check_admin_key(request: Request, admin_api_key: Optional[str]) -> Optional[JSONResponse]:
    if not admin_api_key:
        return JSONResponse(
            status_code=403,
            content={"error": {"type": "permission_error", "message": "Internal admin access is disabled."}},
        )
    return _check_api_key(request, admin_api_key)


def _invalid_request(message: str, *, anthropic: bool = False) -> JSONResponse:
    error = {"type": "invalid_request_error", "message": message}
    return JSONResponse(
        status_code=400,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )

_REQUEST_LOG = logging.getLogger("torad_tpu.requests")


def _request_log_enabled() -> bool:
    return os.environ.get("TORAD_TPU_REQUEST_LOG", "1").strip().lower() not in ("0", "false", "off", "no")


def _log_request(call: Any) -> None:
    usage = getattr(call.span, "usage", None) if call.span is not None else None
    if not isinstance(usage, dict) or not usage:
        e2e_fallback = round(call.elapsed_ms(), 3)
        usage = {
            "prompt_tokens": int(getattr(call, "prompt_tokens", 0) or 0),
            "cached_tokens": int(getattr(call, "cached_tokens", 0) or 0),
            "completion_tokens": int(getattr(call, "decoded_tokens", 0) or 0),
            "ttft_ms": e2e_fallback,
            "decode_ms": 0.0,
            "e2e_ms": e2e_fallback,
            "finish_reason": None,
        }
    request_id = (
        getattr(call.span, "request_id", "")
        if call.span is not None and getattr(call.span, "request_id", "")
        else getattr(call, "request_id", "")
    )
    p_toks = int(usage.get("prompt_tokens", 0) or 0)
    c_toks = int(usage.get("cached_tokens", 0) or 0)
    comp_toks = int(usage.get("completion_tokens", 0) or 0)
    ttft_ms = float(usage.get("ttft_ms", 0.0) or 0.0)
    decode_ms = float(usage.get("decode_ms", 0.0) or 0.0)
    e2e_ms = float(usage.get("e2e_ms", 0.0) or 0.0)
    finish_reason = usage.get("finish_reason")
    payload = {
        "request_id": request_id,
        "tenant_id": call.tenant_id,
        "qos_tier": call.qos_tier,
        "prompt_tokens": p_toks,
        "cached_tokens": c_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "e2e_ms": e2e_ms,
        "finish_reason": finish_reason,
        "error": call._error_code,
    }
    acct = getattr(call, "accounting", None)
    if not isinstance(acct, dict):
        acct = {}
    has_sched_timing = any(
        k in acct for k in ("queued_ms", "prefilling_ms", "decoding_ms", "paused_ms", "parked_ms")
    )
    if has_sched_timing:
        queued_ms = round(float(acct.get("queued_ms", 0.0) or 0.0), 3)
        prefilling_ms = round(float(acct.get("prefilling_ms", 0.0) or 0.0), 3)
        decoding_ms = round(float(acct.get("decoding_ms", 0.0) or 0.0), 3)
        paused_ms = round(float(acct.get("paused_ms", 0.0) or 0.0), 3)
        parked_ms = round(float(acct.get("parked_ms", 0.0) or 0.0), 3)
    else:
        queued_ms = 0.0
        prefilling_ms = round(ttft_ms, 3)
        decoding_ms = round(decode_ms, 3)
        paused_ms = 0.0
        parked_ms = 0.0
    dev_pf = int(getattr(call, "device_prefilled_tokens", 0) or 0)
    dec_toks = int(getattr(call, "decoded_tokens", comp_toks) or 0)
    resumed = bool(acct.get("resumed", c_toks > 0))
    adaptive_verify = bool(acct.get("adaptive_verify", False))
    padded_batch_size = int(acct.get("padded_batch_size", 0) or 0)
    req_line = {
        "request_id": request_id,
        "client": getattr(call, "client", call.tenant_id),
        "tenant_id": call.tenant_id,
        "qos_tier": call.qos_tier,
        "prompt_tokens": p_toks,
        "cached_tokens": c_toks,
        "device_prefilled_tokens": dev_pf,
        "decoded_tokens": dec_toks,
        "queued_ms": queued_ms,
        "prefilling_ms": prefilling_ms,
        "decoding_ms": decoding_ms,
        "paused_ms": paused_ms,
        "parked_ms": parked_ms,
        "ttft_ms": round(ttft_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "resumed": resumed,
        "adaptive_verify": adaptive_verify,
        "padded_batch_size": padded_batch_size,
        "finish_reason": finish_reason,
        "error_code": call._error_code,
    }
    try:
        _REQUEST_LOG.info(json.dumps(payload, separators=(",", ":"), default=str))
    except Exception:
        pass
    try:
        print(
            f"[torad-tpu-req] {json.dumps(req_line, separators=(',', ':'), default=str)}",
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024


def _max_body_bytes() -> int:
    try:
        return max(1, int(os.environ.get("TORAD_TPU_MAX_BODY_BYTES", str(_DEFAULT_MAX_BODY_BYTES))))
    except ValueError:
        return _DEFAULT_MAX_BODY_BYTES


def _request_body_too_large(size: int, limit: int, *, anthropic: bool) -> JSONResponse:
    error = {
        "type": "invalid_request_error",
        "message": f"Request body too large: {size} bytes exceeds the {limit} byte limit.",
    }
    return JSONResponse(
        status_code=413,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )


def _retry_error_status(status: int) -> bool:
    return status in (503, 504)


def _is_overloaded_error(*, http_status: Optional[int] = None, code: str = "") -> bool:
    if http_status in (429, 503, 504):
        return True
    code_l = code.lower()
    return any(k in code_l for k in ("kv", "overload", "deadline", "budget", "capacity"))


def _exception_is_overloaded(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("kv", "overload", "deadline", "budget", "capacity", "timeout"))


class _InferenceMiddleware:
    _OPERATIONS = {
        "/v1/chat/completions": "chat",
        "/v1/completions": "text_completion",
        "/v1/responses": "responses",
        "/v1/messages": "chat",
    }

    def __init__(self, app: Any, *, recorder: GenAITracePropagatorAndRecorderV3, model: str) -> None:
        self.app = app
        self.recorder = recorder
        self.model = model

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "").rstrip("/")
        root_path = scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(root_path + "/"):
            path = path[len(root_path):]
        operation = self._OPERATIONS.get(path)
        if scope["type"] != "http" or scope["method"] != "POST" or operation is None:
            await self.app(scope, receive, send)
            return
        trace, handle = self.recorder.start_span(
            Headers(scope=scope), operation_name=operation, model=self.model, endpoint=path,
        )
        state = scope.setdefault("state", {})
        status = 500
        error: Optional[str] = None

        async def traced_send(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                prop = self.recorder.format_propagation_headers(trace)
                hdrs = MutableHeaders(scope=message)
                hdrs["traceparent"] = prop["traceparent"]
                hdrs["x-trace-id"] = prop["x-trace-id"]
                await send(message)
                status = message["status"]
            else:
                await send(message)

        try:
            await self.app(scope, receive, traced_send)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            slo = state.get("inference_span")
            usage = slo.trace_usage if slo is not None else {}
            self.recorder.finish_span(
                handle, http_status=status, error_type=error or state.get("inference_error"), **usage,
            )


class _RetryAfterMiddleware:
    """Stamp ``Retry-After: 1`` on 503/504 responses so clients back off briefly."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_retry_after(message: Any) -> None:
            if message.get("type") == "http.response.start" and message.get("status") in (503, 504):
                hdrs = MutableHeaders(raw=message["headers"])
                if "retry-after" not in hdrs:
                    hdrs["retry-after"] = "1"
            await send(message)

        await self.app(scope, receive, send_with_retry_after)



def _supports_keyword(fn: Any, name: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    return bool(
        param is not None
        and param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


async def _parse_json_body(
    request: Request, *, anthropic: bool = False
) -> Tuple[Optional[dict[str, Any]], Optional[JSONResponse]]:
    limit = _max_body_bytes()
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > limit:
                return None, _request_body_too_large(int(content_length), limit, anthropic=anthropic)
        except ValueError:
            pass
    try:
        raw_bytes = await request.body()
        if len(raw_bytes) > limit:
            return None, _request_body_too_large(len(raw_bytes), limit, anthropic=anthropic)
        if len(raw_bytes) >= 32768:
            body = await asyncio.to_thread(json.loads, raw_bytes)
        else:
            body = json.loads(raw_bytes)
    except Exception as exc:
        return None, _invalid_request(f"Invalid JSON body: {exc}", anthropic=anthropic)
    if not isinstance(body, dict):
        return None, _invalid_request("Request body must be a JSON object", anthropic=anthropic)
    return body, None
