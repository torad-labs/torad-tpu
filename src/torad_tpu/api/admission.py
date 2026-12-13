# cython: annotation_typing=False
"""Request capacity, sampling capabilities and deadline admission."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, Tuple
import uuid
from fastapi.responses import JSONResponse, Response
from torad_tpu.api.middleware.http import _wait_client_disconnect
from torad_tpu.api.services import ApiServices

if TYPE_CHECKING:
    from torad_tpu.api.generation import GenerationCall


def _available_inference_capacity(services: ApiServices, *, fallback_slots: int = 32) -> Tuple[int, int, float]:
    eng = services.runtime.scheduler.engine
    capacity = getattr(eng, "capacity", None)
    if capacity is not None:
        sample = capacity()
        return sample.free_slots, sample.free_pages, sample.free_pages / max(1, sample.total_pages)
    status = services.runtime.scheduler.status()
    used = status.active + status.prefilling
    return max(0, getattr(eng, "max_slots", fallback_slots) - used), getattr(eng, "global_kv_pages", 1280), 0.9


def _scheduler_is_alive(services: ApiServices) -> bool:
    return services.runtime.scheduler.status().alive


def _sampling_submission_args(services: ApiServices, sampling: Any, logit_bias_plan: Any) -> dict[str, Any]:
    options: dict[str, Any] = {}
    modifiers = {
        name: getattr(sampling, name)
        for name, default in (
            ("top_k", 0),
            ("min_p", 0.0),
            ("frequency_penalty", 0.0),
            ("presence_penalty", 0.0),
            ("repetition_penalty", 1.0),
        )
        if getattr(sampling, name) != default
    }
    if modifiers or logit_bias_plan is not None:
        if "parsed_sampling" in services.policy.submit_keywords:
            options["parsed_sampling"] = sampling
        elif "sampling_params" in services.policy.submit_keywords:
            options["sampling_params"] = sampling
        elif services.policy.submit_accepts_kwargs:
            options["parsed_sampling"] = sampling
        elif modifiers.keys() <= services.policy.submit_keywords:
            options.update(modifiers)
        else:
            raise ValueError("The active scheduler does not support the requested sampling modifiers.")

    if logit_bias_plan is not None:
        if "logit_bias_plan" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs:
            options["logit_bias_plan"] = logit_bias_plan
        elif "logit_bias" in services.policy.submit_keywords:
            options["logit_bias"] = sampling.logit_bias
        elif not ("parsed_sampling" in options or "sampling_params" in options):
            raise ValueError("The active scheduler does not support logit_bias.")
    return options


def _extract_request_deadline(services: ApiServices, headers: Any) -> Any:
    if headers is not None:
        folded = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
        if "x-torad-budget-ms" in folded and "x-torad-remaining-budget-ms" not in folded:
            folded["x-torad-remaining-budget-ms"] = folded["x-torad-budget-ms"]
            return services.policy.deadline_propagator.extract_budget(folded)
    return services.policy.deadline_propagator.extract_budget(headers)


def _prefill_budget_error(services: ApiServices, deadline: Any, *, anthropic: bool = False) -> Optional[JSONResponse]:
    if deadline.source == "default":
        return None
    # Only reject at ingress when the deadline has already expired, or when the caller
    # explicitly opted into strict Torad budget gating (`x-torad-remaining-budget-ms`).
    if deadline.source != "torad_budget_ms" and services.policy.deadline_propagator.remaining_seconds(deadline) > 0.0:
        return None
    viability = services.policy.deadline_propagator.evaluate_prefill_viability(
        deadline, uncached_tokens=0, queued_prefill_tokens_ahead=0,
    )
    if viability.viable:
        return None
    error = {
        "type": "overloaded_error" if anthropic else "timeout_error",
        "code": viability.reason,
        "message": "Not enough time remains for prefill.",
    }
    return JSONResponse(
        status_code=504,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )


def _make_deadline_gate(services: ApiServices,
    deadline: Any, loop: asyncio.AbstractEventLoop, *, wait_on_stream: bool = False
) -> Tuple[dict[str, Any], Optional[asyncio.Future[Optional[str]]]]:
    # Never block `StreamingResponse` (`200 OK` + initial SSE + `: keepalive\n\n`) or
    # convert SDK socket-idle headers (`x-stainless-timeout`, `x-request-timeout-s`) into
    # mid-flight wall-clock kills while the client connection is still open.
    if deadline.source != "torad_budget_ms":
        return {}, None
    if not ("prefill_viability_check" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs):
        return {}, None
    admitted_fut: Optional[asyncio.Future[Optional[str]]] = (
        loop.create_future()
        if (wait_on_stream and getattr(services.runtime.scheduler, "supports_admission_wait", False) and _scheduler_is_alive(services))
        else None
    )

    def _resolve_admitted(val: Optional[str]) -> None:
        if admitted_fut is not None and not admitted_fut.done():
            admitted_fut.set_result(val)

    def _notify_admitted(val: Optional[str]) -> None:
        if admitted_fut is None:
            return
        try:
            loop.call_soon_threadsafe(_resolve_admitted, val)
        except RuntimeError:
            pass

    def _check_viability(uncached_tokens: int) -> Optional[str]:
        if uncached_tokens < 0:
            _notify_admitted(None)
            return None
        verdict = services.policy.deadline_propagator.evaluate_prefill_viability(
            deadline, uncached_tokens=uncached_tokens, queued_prefill_tokens_ahead=0,
        )
        reason = None if verdict.viable else verdict.reason
        _notify_admitted(reason)
        return reason

    return {"prefill_viability_check": _check_viability}, admitted_fut


async def _await_stream_admission(services: ApiServices,
    call: GenerationCall,
    deadline: Any,
    admitted_fut: Optional[asyncio.Future[Optional[str]]],
    *,
    anthropic: bool = False,
) -> Optional[Response]:
    if admitted_fut is None:
        return None
    wait_s = services.policy.deadline_propagator.remaining_seconds(deadline)
    if deadline.source != "torad_budget_ms":
        wait_s = max(0.0, wait_s - deadline.network_margin_s)
    recv_fn = call.request.receive if call.request is not None else None

    admit_task = asyncio.ensure_future(asyncio.shield(admitted_fut))
    disc_task = asyncio.create_task(_wait_client_disconnect(recv_fn)) if callable(recv_fn) else None
    wait_set: set[asyncio.Future[Any]] = {admit_task}
    if disc_task is not None:
        wait_set.add(disc_task)
    try:
        done_set, _ = await asyncio.wait(
            wait_set, timeout=wait_s, return_when=asyncio.FIRST_COMPLETED
        )
        if disc_task is not None and disc_task in done_set and disc_task.exception() is None:
            call.record_error("client_disconnected")
            return Response(status_code=499)
        if admit_task in done_set:
            reject_reason = admit_task.result()
        else:
            reject_reason = "deadline_already_expired"
    finally:
        if disc_task is not None and not disc_task.done():
            disc_task.cancel()
            await asyncio.gather(disc_task, return_exceptions=True)
        if not admit_task.done():
            admit_task.cancel()
            await asyncio.gather(admit_task, return_exceptions=True)
    if reject_reason is None:
        return None
    call.record_error("deadline_exceeded")
    error = {
        "type": "overloaded_error" if anthropic else "timeout_error",
        "code": reject_reason,
        "message": "Not enough time remains for prefill.",
    }
    return JSONResponse(
        status_code=504,
        content={"type": "error", "error": error} if anthropic else {"error": error},
        headers=dict(call.response_headers),
    )


def _scheduler_error_response(
    call: GenerationCall, item: dict[str, Any], *, anthropic: bool = False
) -> JSONResponse:
    if item.get("http_status") == 503:
        call.record_error("overloaded", item=item)
        err = {
            "type": "overloaded_error" if anthropic else "server_error",
            "code": item.get("error_code") or "overloaded",
            "message": item["error"],
        }
        return JSONResponse(
            status_code=503,
            content={"type": "error", "error": err} if anthropic else {"error": err},
            headers=dict(call.response_headers),
        )
    if item.get("http_status") == 504:
        call.record_error("deadline_exceeded", item=item)
        err = {
            "type": "overloaded_error" if anthropic else "timeout_error",
            "code": item.get("error_code") or "insufficient_budget_for_prefill",
            "message": item["error"],
        }
        return JSONResponse(
            status_code=504,
            content={"type": "error", "error": err} if anthropic else {"error": err},
            headers=dict(call.response_headers),
        )
    call.record_error("scheduler_error", item=item)
    if anthropic:
        return JSONResponse(
            status_code=500,
            content={"type": "error", "error": {"type": "api_error", "message": item["error"]}},
        )
    return JSONResponse(status_code=500, content={"error": {"message": item["error"]}})


def _pop_chat_admission(services: ApiServices) -> None:
    decision = services.policy.qos_admission_queue.pop_next()
    if decision is not None and not decision.ticket.payload.done():
        decision.ticket.payload.set_result(None)


async def _wait_chat_admission(services: ApiServices,
    loop: Any, tenant_id: str, qos_tier: str, prompt_size: int, *, deadline: Any = None
) -> None:
    ticket_id = uuid.uuid4().hex
    ready = loop.create_future()
    services.policy.qos_admission_queue.enqueue(
        ticket_id, tenant_id, qos_tier=qos_tier, uncached_tokens=max(1, prompt_size), payload=ready,
    )
    loop.call_soon(partial(_pop_chat_admission, services))
    try:
        if deadline is not None:
            wait_s = services.policy.deadline_propagator.remaining_seconds(deadline)
            if wait_s <= 0.0:
                raise TimeoutError("deadline_already_expired")
            await asyncio.wait_for(asyncio.shield(ready), timeout=wait_s)
        else:
            await asyncio.shield(ready)
    finally:
        if not ready.done():
            services.policy.qos_admission_queue.cancel(ticket_id)
