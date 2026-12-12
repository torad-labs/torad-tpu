# cython: annotation_typing=False
"""Internal KV directory and handoff endpoints."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import os
import time
from typing import Any
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from torad_tpu.fleet.directory import ReplicaKVDigestV3
from torad_tpu.api.middleware.http import (
    _check_admin_key,
    _check_api_key,
    _invalid_request,
    _parse_json_body,
)
from torad_tpu.api.services import ApiServices


def register_handoff(app: FastAPI, services: ApiServices) -> None:
    @app.get("/internal/kv-directory/digest")
    async def export_kv_directory_digest(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(services.runtime.scheduler, "engine", None)
        hashes: set[Any] = set()
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        if pc is not None and hasattr(pc, "_lock") and hasattr(pc, "_entries"):
            with pc._lock:
                hashes.update(pc._entries.keys())
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        if tkv is not None and hasattr(tkv, "_lock") and hasattr(tkv, "_entries"):
            with tkv._lock:
                hashes.update(tkv._entries.keys())
        services.counters.kv_digest_epoch += 1
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", services.config.model_id or "replica-0")
        digest = ReplicaKVDigestV3.from_page_hashes(
            rep_id,
            hashes,
            epoch=services.counters.kv_digest_epoch,
            created_at=(time.time() if services.runtime.clock_fn is time.monotonic else services.runtime.clock_fn()),
            tier_mask=("hbm+ddr5" if tkv is not None else "hbm"),
        )
        return digest.to_dict()

    @app.post("/internal/kv-directory/ingest")
    async def ingest_kv_directory_digest(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        try:
            digest = ReplicaKVDigestV3.from_dict(body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        accepted = services.fleet.kv_page_directory.ingest_digest(digest)
        return {"accepted": accepted, "replica_id": digest.replica_id, "epoch": digest.epoch}

    @app.post("/internal/kv-directory/rank")
    async def rank_kv_donors(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request)
        if body_err is not None or body is None:
            return body_err
        hashes = body.get("page_hashes")
        excludes = body.get("exclude_replicas", [])
        healthy = body.get("healthy_replicas")
        if not isinstance(hashes, list) or any(not isinstance(value, str) for value in hashes):
            return _invalid_request("page_hashes must be a list of hex strings")
        for field_name, values in (("exclude_replicas", excludes), ("healthy_replicas", healthy)):
            if values is None and field_name == "healthy_replicas":
                continue
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                return _invalid_request(f"{field_name} must be a list of replica IDs")
        try:
            candidates = await asyncio.to_thread(
                services.fleet.kv_page_directory.rank_donor_replicas,
                [bytes.fromhex(value) for value in hashes],
                exclude_replicas=excludes,
                healthy_replicas=healthy,
                min_contiguous_pages=body.get("min_contiguous_pages", 1),
            )
        except (TypeError, ValueError) as exc:
            return _invalid_request(str(exc))
        return {"candidates": [asdict(candidate) for candidate in candidates]}

    @app.post("/internal/kv-handoff/negotiate")
    async def kv_handoff_negotiate(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        if services.fleet.kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        raw_hashes = body.get("page_hashes")
        if not isinstance(raw_hashes, list):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "page_hashes must be a list of hex strings"}},
            )
        try:
            cand = [bytes.fromhex(str(h)) for h in raw_hashes]
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid hex page hash: {exc}"}},
            )
        raw_kv_format = body.get("kv_format")
        if raw_kv_format is not None and not isinstance(raw_kv_format, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "kv_format must be a JSON object when provided"}},
            )
        try:
            missing = services.fleet.kv_handoff.filter_missing_page_hashes(cand, source_kv_format=raw_kv_format)
        except ValueError as exc:
            return JSONResponse(
                status_code=409,
                content={"error": {"message": str(exc)}},
            )
        return {
            "missing_page_hashes": [h.hex() for h in missing],
            "kv_format": dict(services.fleet.kv_handoff.tiered_kv.kv_descriptor),
        }

    @app.post("/internal/kv-handoff/import")
    async def kv_handoff_import(request: Request):
        auth_err = _check_admin_key(request, services.config.admin_api_key)
        if auth_err is not None:
            return auth_err
        if services.fleet.kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        raw_bundle = await request.body()
        try:
            res = await asyncio.to_thread(services.fleet.kv_handoff.import_handoff_bundle, raw_bundle)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except (ValueError, RuntimeError) as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        return res
