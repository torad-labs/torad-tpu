# cython: annotation_typing=False
"""Batch HTTP endpoints and idle-time execution."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import logging
from typing import Any, Callable, Optional, Tuple
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from torad_tpu.api.middleware.http import _check_api_key, _parse_json_body
from torad_tpu.api.services import ApiServices
from torad_tpu.api.admission import _available_inference_capacity
from torad_tpu.api.generation import GenerationCall
from torad_tpu.api.openai.chat import _generate_chat


async def _batch_transaction(_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    # Cancelling a to_thread await does not cancel SQLite work. Finish the
    # transaction before lifespan closes the spool; unfinished leases recover on open.
    transaction = asyncio.create_task(asyncio.to_thread(_fn, *args, **kwargs))
    try:
        return await asyncio.shield(transaction)
    except asyncio.CancelledError:
        await transaction
        raise


def _batch_unavailable(*, anthropic: bool = False) -> JSONResponse:
    error = {"type": "overloaded_error", "message": "Batch service is unavailable."}
    return JSONResponse(
        status_code=503,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )


async def _execute_offline_batches(services: ApiServices) -> None:
    pending_result: Optional[Tuple[str, Any, dict[str, Any]]] = None
    while True:
        try:
            if pending_result is not None:
                batch_id, item, outcome = pending_result
                record_dispatched = getattr(services.batches.offline_batch_spooler, "record_dispatched_item_result", None)
                if callable(record_dispatched):
                    await _batch_transaction(
                        record_dispatched,
                        batch_id,
                        item.custom_id,
                        dispatch_generation=item.dispatch_generation,
                        **outcome,
                    )
                else:
                    # Only older test doubles lack the generation-fenced API.
                    await _batch_transaction(
                        services.batches.offline_batch_spooler.record_item_result,
                        batch_id,
                        item.custom_id,
                        **outcome,
                    )
                pending_result = None
            services.batches.batch_work_ready.clear()
            if not (await _batch_transaction(services.batches.offline_batch_spooler.stats))["queued_items"]:
                if not services.batches.batch_work_ready.is_set():
                    await services.batches.batch_work_ready.wait()
                continue
            status = services.runtime.scheduler.status()
            n_active = status.active + status.prefilling
            n_pending = status.pending + status.incoming + status.paused + int(status.in_flight)
            inflight, idle_s = services.telemetry.activity.snapshot(scheduler_busy=status.busy)
            if (
                status.alive
                and not services.runtime.preempt_watcher.draining
                and (services.runtime.numerical_canary is None or services.runtime.numerical_canary.healthy)
            ):
                engine = services.runtime.scheduler.engine
                capacity = getattr(engine, "capacity", None)
                if capacity is not None:
                    sample = capacity()
                    free_slots_cap = sample.free_slots
                    free_ratio = sample.available_pages / sample.total_pages if sample.total_pages else 1.0
                else:
                    free_slots_cap, _, _ = _available_inference_capacity(services, fallback_slots=1)
                    free_ratio = 1.0
                leased = await _batch_transaction(
                    services.batches.offline_batch_spooler.pop_dispatchable_items,
                    active_interactive_count=max(n_active, inflight),
                    pending_interactive_count=n_pending,
                    last_interactive_completed_age_s=idle_s,
                    free_slots=min(1, free_slots_cap),
                    free_hbm_ratio=free_ratio,
                )
                if leased:
                    batch_id, item = leased[0]
                    # Its own tenant: batch decode must not raise the fair-share
                    # counter of unlabeled interactive clients ("default").
                    call = GenerationCall(services,
                        "offline-batch",
                        "background",
                        large_body=item.estimated_prompt_tokens > 8 * 1024,
                        track_activity=False,
                        enforce_rate_limits=False,
                    )
                    try:
                        call.configure_seed(item.body.get("seed"))
                        result = await _generate_chat({**item.body, "stream": False}, call)
                        if isinstance(result, Response):
                            parsed_body = await asyncio.to_thread(json.loads, bytes(result.body))
                            if result.status_code >= 400:
                                err_obj = parsed_body.get("error", {})
                                err_msg = (
                                    err_obj.get("message")
                                    if isinstance(err_obj, dict)
                                    else str(err_obj)
                                )
                                outcome = {"error": str(err_msg or f"HTTP {result.status_code}")}
                            else:
                                outcome = {"response_body": parsed_body}
                        else:
                            outcome = {"response_body": result}
                    except Exception as exc:
                        outcome = {"error": str(exc).strip() or type(exc).__name__}
                    finally:
                        call.close()
                    # Preserve the completed result across transient database failures.
                    pending_result = (batch_id, item, outcome)
                    continue
            # Queued work waits for interactive traffic to settle and then checks idle headroom.
            await asyncio.sleep(services.config.batch_poll_interval_s)
        except Exception:
            logging.getLogger(__name__).exception("Offline batch executor failed; retrying")
            await asyncio.sleep(services.config.batch_poll_interval_s)


def register_batches(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/batches")
    async def create_offline_batch(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        ctype = (request.headers.get("content-type") or "").lower()
        batch_id: Optional[str] = None
        if "application/json" in ctype and "jsonl" not in ctype:
            body, body_err = await _parse_json_body(request, anthropic=False)
            if body_err is not None or body is None:
                return body_err
            raw_jsonl = body.get("jsonl")
            if not isinstance(raw_jsonl, str):
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": "jsonl field must be a string"}},
                )
            raw_bid = body.get("batch_id")
            if raw_bid is not None:
                batch_id = str(raw_bid)
        else:
            raw_bytes = await request.body()
            raw_jsonl = raw_bytes.decode("utf-8", errors="replace")
            batch_id = request.query_params.get("batch_id")
        try:
            summary = await asyncio.to_thread(
                services.batches.offline_batch_spooler.submit_jsonl_batch, raw_jsonl, batch_id=batch_id
            )
        except RuntimeError:
            return _batch_unavailable()
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        services.batches.batch_work_ready.set()
        return asdict(summary)

    @app.post("/v1/batches/{batch_id}/cancel")
    async def cancel_offline_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        try:
            summary = await asyncio.to_thread(services.batches.offline_batch_spooler.cancel_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable()
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return asdict(summary)

    @app.get("/v1/batches/{batch_id}/results")
    async def export_offline_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(services.batches.offline_batch_spooler.export_results_jsonl, batch_id)
        except RuntimeError:
            return _batch_unavailable()
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-ndjson")

    @app.post("/v1/messages/batches")
    async def create_anthropic_message_batch(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        try:
            summary = await asyncio.to_thread(services.batches.anthropic_batches_adapter.submit_message_batch, body)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        services.batches.batch_work_ready.set()
        return summary

    @app.get("/v1/messages/batches/{batch_id}")
    async def get_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(services.batches.anthropic_batches_adapter.get_message_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.post("/v1/messages/batches/{batch_id}/cancel")
    async def cancel_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(services.batches.anthropic_batches_adapter.cancel_message_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.get("/v1/messages/batches/{batch_id}/results")
    async def export_anthropic_message_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(
                services.batches.anthropic_batches_adapter.export_message_batch_results_jsonl, batch_id
            )
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-jsonl")
