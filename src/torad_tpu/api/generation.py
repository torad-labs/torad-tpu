# cython: annotation_typing=False
"""One lifecycle for cancellation, quota, idempotency, accounting and replay."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Awaitable, Callable, Optional, Sequence, Tuple
from fastapi import Request
from fastapi.responses import JSONResponse, Response
from torad_tpu.api.middleware.idempotency import IdempotencyAcquireResultV3
from torad_tpu.observability.slo import resolve_client_tag
from torad_tpu.api.streaming.backpressure import merge_stream_delta_dicts
from torad_tpu.scheduler.policy.shaping import classify_qos_tier
from torad_tpu.api.middleware.http import (
    _CLIENT_GONE,
    _check_api_key,
    _invalid_request,
    _log_request,
    _parse_json_body,
    _request_log_enabled,
    _run_until_client_disconnect,
)
from torad_tpu.api.streaming.response import _GenerationStream
from torad_tpu.api.activity import _SLOSpan
from torad_tpu.api.services import ApiServices
from torad_tpu.api.diagnostics import _observe_dspark_window


def _maybe_coalesce_ready_backlog(services: ApiServices,
    first_item: dict[str, Any],
    out_q: Any,
    seen_first_box: list[bool],
) -> dict[str, Any]:
    if first_item.get("done") or "error" in first_item or first_item.get("tool_calls"):
        return first_item
    if not seen_first_box[0]:
        seen_first_box[0] = True
        return first_item
    aq = getattr(out_q, "_aq", None)
    raw_dq = getattr(aq, "_queue", None) if (aq is not None and getattr(out_q, "_async_active", False)) else None
    if raw_dq is None or len(raw_dq) < 2:
        return first_item
    merged = first_item
    for _ in range(7):
        if not raw_dq:
            break
        nxt = raw_dq[0]
        if not isinstance(nxt, dict) or nxt.get("done") or "error" in nxt or nxt.get("tool_calls"):
            break
        if "\n" in (merged.get("content") or ""):
            break
        try:
            cand = merge_stream_delta_dicts(merged, nxt)
        except ValueError:
            break
        aq.get_nowait()
        merged = cand
        services.counters.sse_coalesces += 1
    return merged


class _GenerationCall:
    """Own one request's cancellation, quota reservation, coalescer, and replay lease."""

    def __init__(
        self, services: ApiServices,
        tenant_id: str,
        qos_tier: str,
        *,
        headers: Any = None,
        request: Optional[Request] = None,
        request_state: Any = None,
        large_body: bool = False,
        track_activity: bool = True,
        enforce_rate_limits: bool = True,
    ) -> None:
        self.services = services
        self.tenant_id = tenant_id
        self.client = resolve_client_tag(headers, tenant_id)
        self.qos_tier = qos_tier
        self.headers = headers if headers is not None else {}
        self.request = request
        self.request_state = request_state
        self.large_body = large_body
        self.track_activity = track_activity
        self.enforce_rate_limits = enforce_rate_limits
        self._clock = self.services.runtime.clock_fn
        self.t0 = float(self.services.runtime.clock_fn())
        self.cancelled = threading.Event()
        self._error_code: Optional[str] = None
        self.reservation_id: Optional[str] = None
        self.response_headers: dict[str, str] = {}
        self.idem_lease: Optional[IdempotencyAcquireResultV3] = None
        self.sse_stream_buf: Optional[Any] = None
        self.request_id: str = ""
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.device_prefilled_tokens: int = 0
        self.decoded_tokens: int = 0
        self.output_tokens: int = 0
        self.accounting: Optional[dict[str, Any]] = None
        self.span: Optional[_SLOSpan] = None
        self.activity_entered: bool = False
        self._ever_entered_activity: bool = False
        self._accounting_recorded: bool = False
        self._idempotency_replayed: bool = False
        self.closed: bool = False

    def elapsed_ms(self) -> float:
        return max(0.0, (float(self._clock()) - self.t0) * 1000.0)

    def record_error(self, code: str, *, item: Optional[dict[str, Any]] = None) -> None:
        if self._error_code is None:
            self._error_code = code
        if self.request_state is not None:
            self.request_state.inference_error = code
        if isinstance(item, dict):
            acct = item.get("request_accounting")
            if isinstance(acct, dict):
                self.accounting = acct
            if item.get("prompt_tokens") is not None:
                self.prompt_tokens = max(self.prompt_tokens, max(0, int(item["prompt_tokens"])))
            if item.get("cached_tokens") is not None:
                self.cached_tokens = max(self.cached_tokens, max(0, int(item["cached_tokens"])))
            if item.get("completion_tokens") is not None:
                self.output_tokens = max(self.output_tokens, max(0, int(item["completion_tokens"])))
            if item.get("device_prefilled_tokens") is not None:
                self.device_prefilled_tokens = max(
                    self.device_prefilled_tokens, max(0, int(item["device_prefilled_tokens"]))
                )
            elif item.get("done"):
                self.device_prefilled_tokens = max(
                    self.device_prefilled_tokens, max(0, self.prompt_tokens - self.cached_tokens)
                )

    def reserve(
        self, prompt_tokens_count: int, max_output_tokens: int, *, anthropic: bool = False
    ) -> Optional[JSONResponse]:
        has_ovr_fn = getattr(self.services.policy.rate_limiter, "has_override", None)
        has_ovr = (
            bool(has_ovr_fn(self.tenant_id))
            if callable(has_ovr_fn)
            else (self.tenant_id in getattr(self.services.policy.rate_limiter, "_overrides", ()))
        )
        if not self.enforce_rate_limits or not (self.services.config.enforce_rate_limits or has_ovr):
            return None
        decision = self.services.policy.rate_limiter.check_and_reserve(
            self.tenant_id,
            qos_tier=self.qos_tier,
            uncached_input_tokens=prompt_tokens_count,
            cached_input_tokens=0,
            reserved_output_tokens=min(max(1, max_output_tokens), 1024),
        )
        rate_headers = (
            self.services.policy.rate_limiter.format_anthropic_headers(decision)
            if anthropic
            else self.services.policy.rate_limiter.format_openai_headers(decision)
        )
        self.response_headers.update(rate_headers)
        if decision.allowed:
            self.reservation_id = decision.reservation_id
            return None
        retry = next((v for k, v in rate_headers.items() if k.lower() == "retry-after"), "1")
        error: dict[str, Any] = {
            "type": "rate_limit_error",
            "message": f"Rate limit exceeded on {decision.limiting_dimension}; retry after {retry}s.",
        }
        if anthropic:
            payload: dict[str, Any] = {"type": "error", "error": error}
        else:
            error["code"] = "rate_limit_exceeded"
            payload = {"error": error}
        return JSONResponse(status_code=429, headers=dict(self.response_headers), content=payload)

    def begin_execution(self) -> _SLOSpan:
        if self.span is None:
            self.span = _SLOSpan(
                self.tenant_id,
                self.services.telemetry.slo_recorder,
                self.services.runtime.clock_fn,
                flight_recorder=self.services.telemetry.flight_recorder,
                qos_shaper=self.services.policy.qos_shaper,
                quota_ledger=self.services.policy.quota_ledger,
                prompt_cache_savings=self.services.telemetry.prompt_cache_savings,
                qos_tier=self.qos_tier,
            )
            if self.request_state is not None:
                self.request_state.inference_span = self.span
        if self.track_activity and not self.activity_entered:
            self.services.telemetry.activity.enter()
            self.activity_entered = True
            self._ever_entered_activity = True
        return self.span

    def bind_request(self, request_id: str, prompt_len: int) -> None:
        self.request_id = str(request_id)
        self.prompt_tokens = max(0, int(prompt_len))
        if self.span is not None:
            self.span.bind_request(request_id, prompt_len)

    def submit(
        self,
        prompt_tokens: list[int],
        *,
        vision_spans: Sequence[Any] = (),
        precomputed_page_hashes: Optional[Tuple[bytes, ...]] = None,
        **kwargs: Any,
    ) -> Tuple[str, Any]:
        self.begin_execution()
        if self.services.policy.submit_accepts_kwargs or "background" in self.services.policy.submit_keywords:
            kwargs["background"] = self.qos_tier == "background"
        if vision_spans and (self.services.policy.submit_accepts_kwargs or "vision_spans" in self.services.policy.submit_keywords):
            kwargs["vision_spans"] = tuple(vision_spans)
        if precomputed_page_hashes is not None and (
            self.services.policy.submit_accepts_kwargs or "precomputed_page_hashes" in self.services.policy.submit_keywords
        ):
            kwargs["precomputed_page_hashes"] = precomputed_page_hashes
        request_id, out_q = self.services.runtime.scheduler.submit(
            prompt_tokens, tenant_id=self.tenant_id, cancelled=self.cancelled, **kwargs,
        )
        self.bind_request(request_id, len(prompt_tokens))
        return request_id, out_q

    def open_sse_coalescer(self) -> Any:
        buf = self.services.policy.sse_coalescer_policy.open_stream()
        self.sse_stream_buf = buf
        return buf

    def on_chunk(self) -> None:
        self.services.counters.last_token_monotonic = float(self.services.runtime.clock_fn())
        if self.span is not None:
            self.span.on_chunk()

    def _fetch_scheduler_accounting(self) -> Optional[dict[str, Any]]:
        if self.accounting is not None:
            return self.accounting
        if not self.request_id:
            return None
        pop_fn = getattr(self.services.runtime.scheduler, "pop_request_accounting", None)
        if callable(pop_fn):
            try:
                acct = pop_fn(self.request_id)
                if isinstance(acct, dict):
                    self.accounting = acct
                    return acct
            except Exception:
                pass
        return None

    def finish(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        finish_reason: str,
        accounting: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            _observe_dspark_window(self.services)
        except Exception:
            pass
        if isinstance(accounting, dict):
            self.accounting = accounting
        acct = self._fetch_scheduler_accounting() or {}
        p_toks = max(0, int(prompt_tokens))
        c_toks = max(0, int(cached_tokens))
        comp = max(0, int(completion_tokens))
        dev_pf = (
            max(0, int(acct["device_prefilled_tokens"]))
            if "device_prefilled_tokens" in acct
            else max(0, p_toks - c_toks)
        )
        dec_toks = (
            max(comp, int(acct["decoded_tokens"]))
            if "decoded_tokens" in acct
            else comp
        )
        self.prompt_tokens = p_toks
        self.cached_tokens = c_toks
        self.device_prefilled_tokens = dev_pf
        self.decoded_tokens = dec_toks
        self.output_tokens = comp
        if self.output_tokens > 0 and self.services.counters.last_token_monotonic is None:
            self.services.counters.last_token_monotonic = float(self.services.runtime.clock_fn())
        if self.span is not None:
            self.span.finish(
                prompt_tokens=p_toks,
                cached_tokens=c_toks,
                completion_tokens=comp,
                finish_reason=finish_reason,
                device_prefilled_tokens=dev_pf,
                is_error=False,
            )
        if not self._accounting_recorded:
            self._accounting_recorded = True
            self.services.telemetry.client_counters.record(
                self.client,
                prompt_tokens=p_toks,
                cached_tokens=c_toks,
                device_prefilled_tokens=dev_pf,
                decoded_tokens=dec_toks,
                is_error=False,
            )

    def _finalize_error_accounting(self) -> None:
        if self._accounting_recorded or self._idempotency_replayed:
            return
        self._accounting_recorded = True
        try:
            _observe_dspark_window(self.services)
        except Exception:
            pass
        acct = self._fetch_scheduler_accounting() or {}
        p_toks = max(0, int(acct.get("prompt_tokens", self.prompt_tokens) or 0))
        c_toks = max(0, int(acct.get("cached_tokens", self.cached_tokens) or 0))
        dev_pf = max(0, int(acct.get("device_prefilled_tokens", self.device_prefilled_tokens) or 0))
        dec_toks = max(0, int(acct.get("decoded_tokens", self.output_tokens) or 0))
        err_code = (
            self._error_code
            or (str(acct["error_code"]) if acct.get("error_code") else None)
            or ("client_disconnected" if self.cancelled.is_set() else "error")
        )
        if self._error_code is None:
            self._error_code = err_code
        self.prompt_tokens = p_toks
        self.cached_tokens = c_toks
        self.device_prefilled_tokens = dev_pf
        self.decoded_tokens = dec_toks
        if self.span is not None and not self.span.recorded:
            self.span.finish(
                prompt_tokens=p_toks,
                cached_tokens=c_toks,
                completion_tokens=dec_toks,
                finish_reason=f"error:{err_code}",
                device_prefilled_tokens=dev_pf,
                is_error=True,
            )
        if self.track_activity and not self._ever_entered_activity:
            self.services.telemetry.activity.record_completed_without_enter()
            self._ever_entered_activity = True
        self.services.telemetry.client_counters.record(
            self.client,
            prompt_tokens=p_toks,
            cached_tokens=c_toks,
            device_prefilled_tokens=dev_pf,
            decoded_tokens=dec_toks,
            is_error=True,
        )

    def incomplete_response(self, *, anthropic: bool = False) -> Optional[JSONResponse]:
        if self.span is None or self.span.recorded:
            return None
        self.record_error("generation_incomplete")
        payload: dict[str, Any] = {
            "error": {
                "type": "overloaded_error" if anthropic else "server_error",
                "message": "Generation ended without a terminal result.",
            }
        }
        if anthropic:
            payload["type"] = "error"
        return JSONResponse(status_code=503, content=payload, headers=dict(self.response_headers))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.cancelled.set()
        log = logging.getLogger(__name__)
        if not self._accounting_recorded and not self._idempotency_replayed:
            try:
                self._finalize_error_accounting()
            except Exception:
                log.exception("Could not finalize error accounting")
        if self.idem_lease is not None:
            lease, self.idem_lease = self.idem_lease, None
            try:
                self.services.policy.idempotency_registry.abort_inflight(lease.scoped_key_hash)
            except Exception:
                log.exception("Could not release the idempotency lease")
        if self.reservation_id is not None:
            res_id, self.reservation_id = self.reservation_id, None
            try:
                self.services.policy.rate_limiter.reconcile_completion(
                    res_id, actual_output_tokens=self.output_tokens,
                )
            except Exception:
                log.exception("Could not reconcile the rate-limit reservation")
        if self.sse_stream_buf is not None:
            buf, self.sse_stream_buf = self.sse_stream_buf, None
            try:
                buf.close()
            except Exception:
                log.exception("Could not close SSE coalescer stream")
        if self.span is not None:
            try:
                self.span.release()
            except Exception:
                log.exception("Could not release generation telemetry")
        if self.activity_entered:
            self.activity_entered = False
            try:
                self.services.telemetry.activity.exit()
            except Exception:
                log.exception("Could not release the activity counter")
        if _request_log_enabled() and not self._idempotency_replayed:
            _log_request(self)


async def _await_leader_lease(services: ApiServices, scoped_key_hash: str) -> Optional[IdempotencyAcquireResultV3]:
    wait_async = getattr(services.policy.idempotency_registry, "wait_for_leader_async", None)
    cls_wait = getattr(type(services.policy.idempotency_registry), "wait_for_leader", None)
    inst_wait = getattr(services.policy.idempotency_registry, "wait_for_leader", None)
    sync_overridden = getattr(inst_wait, "__func__", inst_wait) is not cls_wait
    if callable(wait_async) and not sync_overridden:
        return await wait_async(scoped_key_hash)
    return await asyncio.to_thread(services.policy.idempotency_registry.wait_for_leader, scoped_key_hash)


async def _dispatch_generation(services: ApiServices,
    request: Request,
    body: dict[str, Any],
    generate: Callable[[dict[str, Any], _GenerationCall], Any],
    *,
    anthropic: bool = False,
) -> Any:
    tenant, qos = classify_qos_tier(request.headers, body)
    call = _GenerationCall(services,
        tenant,
        qos,
        headers=request.headers,
        request=request,
        request_state=getattr(request, "state", None),
        large_body=len(await request.body()) > 32 * 1024,
    )
    streaming = False

    def idem_error(status: int, message: str) -> JSONResponse:
        error: dict[str, Any] = {"error": {"type": "idempotency_error", "message": message}}
        if anthropic:
            error["type"] = "error"
        return JSONResponse(status_code=status, content=error)

    try:
        try:
            key = services.policy.idempotency_registry.extract_idempotency_key(request.headers)
        except ValueError as exc:
            return _invalid_request(str(exc), anthropic=anthropic)
        if key is not None:
            if call.large_body:
                acquisition = await asyncio.to_thread(
                    services.policy.idempotency_registry.begin,
                    tenant,
                    key,
                    endpoint=request.url.path,
                    body=body,
                    is_stream=bool(body.get("stream")),
                )
            else:
                acquisition = services.policy.idempotency_registry.begin(
                    tenant,
                    key,
                    endpoint=request.url.path,
                    body=body,
                    is_stream=bool(body.get("stream")),
                )
            if acquisition.action == "conflict_payload_mismatch":
                return idem_error(422, "Idempotency-Key reused with different request payload")
            if acquisition.action == "conflict_stream_in_flight":
                return idem_error(409, "Streaming request with this Idempotency-Key is already in flight")
            if acquisition.action == "leader_execute":
                call.idem_lease = acquisition
            else:
                if acquisition.action == "follower_await":
                    # Preserve the exact _AcquiredKey handle so followers wait on the
                    # observed leader generation rather than a later replacement.
                    acquisition = await _await_leader_lease(services, acquisition.scoped_key_hash)
                if acquisition is not None and acquisition.cached_response_bytes is not None:
                    call._idempotency_replayed = True
                    return Response(
                        content=acquisition.cached_response_bytes,
                        status_code=acquisition.cached_status_code or 200,
                        headers=acquisition.cached_headers,
                    )
                return idem_error(409, "Concurrent leader execution aborted; retry request")

        if body.get("stream"):
            result = await generate(body, call)
        else:
            # A whole-body response would otherwise keep generating to max_tokens,
            # holding a slot, KV pages and the reservation for a client that left.
            result = await _run_until_client_disconnect(generate(body, call), request)
            if result is _CLIENT_GONE:
                call.record_error("client_disconnected")
                return Response(status_code=499)
        if isinstance(result, _GenerationStream):
            streaming = True
            return result
        if isinstance(result, Response) and result.status_code >= 400 and call._error_code is None:
            call.record_error(f"http_{result.status_code}")
        if call.idem_lease is not None or call.response_headers:
            if not isinstance(result, Response):
                result = JSONResponse(content=result, headers=call.response_headers)
            if (
                call.idem_lease is not None
                and result.status_code < 400
                and not call.cancelled.is_set()
            ):
                services.policy.idempotency_registry.complete_success(
                    call.idem_lease.scoped_key_hash,
                    status_code=result.status_code,
                    response_bytes=result.body,
                )
                call.idem_lease = None
        return result
    finally:
        if not streaming:
            call.close()


async def handle_generation(
    services: ApiServices,
    request: Request,
    generate: Callable[[dict[str, Any], _GenerationCall], Awaitable[Any]],
    *,
    anthropic: bool = False,
    require_alive: bool = False,
) -> Any:
    auth_err = _check_api_key(request, services.config.api_key)
    if auth_err is not None:
        return auth_err
    runtime = services.runtime
    if runtime.preempt_watcher.draining:
        reason = "preempting_draining"
        message = "TPU node received Spot preemption notice and is draining; retry on replacement."
    elif runtime.numerical_canary is not None and not runtime.numerical_canary.healthy:
        reason = "numerical_canary_unhealthy"
        message = "TPU node failed its numerical integrity check; retry on a healthy node."
    elif require_alive and not runtime.scheduler.status().alive:
        reason = None
        message = "Scheduler thread is not running"
    else:
        body, error = await _parse_json_body(request, anthropic=anthropic)
        if error is not None or body is None:
            return error
        return await _dispatch_generation(services, request, body, generate, anthropic=anthropic)

    if anthropic:
        content = {"type": "error", "error": {"type": "overloaded_error", "message": message}}
    else:
        detail = {"type": "server_error", "message": message}
        if reason is not None:
            detail["code"] = reason
        content = {"error": detail}
    return JSONResponse(status_code=503, content=content)
