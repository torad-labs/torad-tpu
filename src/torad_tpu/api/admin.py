# cython: annotation_typing=False
"""Diagnostics and operator endpoints."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import os
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from torad_tpu.observability.topology import format_topology_markdown
from torad_tpu.observability.prometheus import render_engine_component_gauges
from torad_tpu.engine.sessions.checkpoint import CrossUpgradeWarmStateBundleV3
from torad_tpu.fleet.evacuation import EvacuableSessionCandidate
from torad_tpu.api.middleware.http import (
    _check_admin_key,
    _check_api_key,
    _invalid_request,
    _parse_json_body,
)
from torad_tpu.api.services import ApiServices
from torad_tpu.api.diagnostics import _canary_gate_status, _prefix_cache_stats


def register_admin(app: FastAPI, services: ApiServices) -> None:
    @app.get("/props")
    async def llama_compat_props(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        return {
            "model_alias": services.config.model_id,
            "model_path": services.config.model_id,
            "default_generation_settings": {
                "n_ctx": int(services.config.max_context),
            },
        }

    @app.post("/tokenize")
    async def llama_compat_tokenize(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        body, error = await _parse_json_body(request)
        if error is not None or body is None:
            return error
        content = body.get("content")
        if not isinstance(content, str):
            return _invalid_request("`content` must be a string.")
        add_special = bool(body.get("add_special", False))

        def _do_tokenize() -> list[int]:
            enc = services.prompts.tokenizer.encode(content, add_special_tokens=add_special)
            return [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]

        toks = await asyncio.to_thread(_do_tokenize)
        return {"tokens": toks}

    @app.get("/internal/canary/status")
    async def canary_status(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        return _canary_gate_status(services)

    @app.post("/internal/spot/evacuation-plan")
    async def spot_evacuation_plan(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        body, error = await _parse_json_body(request)
        if error is not None or body is None:
            return error
        try:
            candidates = [
                EvacuableSessionCandidate(**{
                    **item,
                    "page_hashes": tuple(item.get("page_hashes", ())),
                })
                for item in body.get("candidates", ())
            ]
            plan = services.fleet.spot_evacuator.build_evacuation_plan(
                candidates,
                healthy_peer_replicas=body.get("healthy_peer_replicas", ()),
                peer_free_kv_pages=body.get("peer_free_kv_pages"),
            )
        except (TypeError, ValueError, AttributeError) as exc:
            return _invalid_request(str(exc))
        return asdict(plan)

    @app.post("/internal/traces/drain")
    async def drain_traces(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        return services.telemetry.trace_recorder.drain_otlp_json_batch()

    @app.get("/internal/warm-state/export")
    async def warm_state_export(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or services.config.api_key or ""
        eng_curr = getattr(services.runtime.scheduler, "engine", None)
        raw = await asyncio.to_thread(
            CrossUpgradeWarmStateBundleV3.export_bytes,
            auto_pin_detector=services.prompts.auto_pin_detector,
            turn_token_cache=services.prompts.turn_token_cache,
            repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
            hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
        )
        return Response(content=raw, media_type="application/octet-stream")

    @app.post("/internal/warm-state/import")
    async def warm_state_import(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        raw = await request.body()
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or services.config.api_key or ""
        eng_curr = getattr(services.runtime.scheduler, "engine", None)
        try:
            summary = await asyncio.to_thread(
                CrossUpgradeWarmStateBundleV3.import_bytes,
                raw,
                auto_pin_detector=services.prompts.auto_pin_detector,
                turn_token_cache=services.prompts.turn_token_cache,
                repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
                hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
            )
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        enqueue_pin_fn = getattr(services.runtime.scheduler, "enqueue_auto_pin", None)
        if callable(enqueue_pin_fn):
            for pin_name, pin_toks in summary.replay_pin_queue:
                enqueue_pin_fn(list(pin_toks), name=pin_name)
        return {
            "pins_restored": summary.pins_restored,
            "turn_entries_restored": summary.turn_entries_restored,
            "tenant_spans_restored": summary.tenant_spans_restored,
            "total_tokens_restored": summary.total_tokens_restored,
            "queued_for_replay": len(summary.replay_pin_queue),
        }

    @app.get("/internal/flight-recorder/bundle")
    async def flight_recorder_bundle(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        eng = services.runtime.scheduler.engine
        pc_stats = await _prefix_cache_stats(eng)
        raw = services.telemetry.flight_recorder.export_incident_bundle(
            prefix_cache_stats=pc_stats,
            slo_snapshot=services.telemetry.slo_recorder.snapshot(),
            hbm_free_pages=(eng.capacity().free_pages if hasattr(eng, "capacity") else None),
            hbm_total_pages=getattr(eng, "global_kv_pages", None),
        )
        return Response(content=raw, media_type="application/json")

    @app.get("/metrics/prometheus")
    async def metrics_prometheus(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(services.runtime.scheduler, "engine", None)
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        moe_an = getattr(eng, "moe_load_analyzer", None) if eng is not None else None
        cl_gov_fn = getattr(services.runtime.scheduler, "closed_loop_governor_stats", None)
        comp_prom = render_engine_component_gauges(
            dspark_stats=(ds_guard.stats() if ds_guard is not None else None),
            moe_stats=(moe_an.stats() if moe_an is not None else None),
            governor_stats=(cl_gov_fn() if callable(cl_gov_fn) else None),
        )
        prom = services.telemetry.slo_recorder.render_prometheus(
            extra_gauges={"inkling_dspark_window_avg_accepted": services.telemetry.dspark_window.window_avg_accepted()}
        )
        return PlainTextResponse(
            prom + services.policy.quota_ledger.render_prometheus() + comp_prom,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/internal/alerts")
    async def internal_alerts(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(services.runtime.scheduler, "engine", None)
        slo_snap = services.telemetry.slo_recorder.snapshot()
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        ds_drift = bool(ds_guard.stats().get("global_drift_alert", False)) if ds_guard is not None else False
        total_p = int(getattr(eng, "global_kv_pages", 0) or 0)
        free_p = eng.capacity().free_pages if hasattr(eng, "capacity") else 0
        hbm_util = ((total_p - free_p) / total_p) if total_p > 0 else 0.0
        canary_ok = 1.0 if (services.runtime.numerical_canary is None or bool(services.runtime.numerical_canary.healthy)) else 0.0
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", services.config.model_id or "replica-0")
        transitions = services.telemetry.alert_evaluator.evaluate_replica(
            rep_id,
            {
                "itl_p95_ms": float((slo_snap.get("max_itl_ms") or {}).get("p95", 0.0)),
                "ttft_p95_ms": float((slo_snap.get("ttft_ms") or {}).get("p95", 0.0)),
                "hbm_utilization": hbm_util,
                "dspark_drift_alert": (1.0 if ds_drift else 0.0),
                "canary_healthy": canary_ok,
            },
        )
        return {
            "replica_id": rep_id,
            "transitions": [a.__dict__ for a in transitions],
            "active_alerts": [a.__dict__ for a in services.telemetry.alert_evaluator.active_alerts()],
        }

    @app.get("/internal/kv-topology")
    async def internal_kv_topology(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(services.runtime.scheduler, "engine", None)
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        sess_map = getattr(eng, "sessions", None) or {}
        pt_snap = {sid: tuple(s.page_table) for sid, s in list(sess_map.items())}
        report = services.telemetry.kv_topology_inspector.inspect(
            prefix_cache=pc,
            tiered_kv=tkv,
            active_session_page_tables=pt_snap,
        )
        if request.query_params.get("format") == "markdown":
            return PlainTextResponse(format_topology_markdown(report))
        return asdict(report)

    @app.get("/v1/models")
    async def list_models(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        return {
            "object": "list",
            "data": [
                {
                    "id": services.config.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "torad-labs",
                    "context_window": services.config.advertised_context,
                }
            ],
        }
