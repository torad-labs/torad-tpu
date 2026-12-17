# cython: annotation_typing=False
"""Readiness, cached HBM and serving telemetry."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import time
from typing import Any, Optional
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from torad_tpu import __version__ as _TORAD_TPU_VERSION, get_build_sha as _get_torad_tpu_build_sha
from torad_tpu.api.middleware.http import _check_api_key
from torad_tpu.api.services import ApiServices
from torad_tpu.observability.flight import STREAM_DETAIL_FIELDS

# Dedicated single-worker executor so `/metrics` never queues behind concurrent
# 250K-300K prompt tokenizations running in `asyncio.to_thread`'s default pool.
_METRICS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torad-metrics")


def _read_or_seed_chip0_hbm_gib(services: ApiServices, *, stalled: bool = False) -> float:
    eng = getattr(services.runtime.scheduler, "engine", None)
    if eng is None:
        return 0.0
    cached_hbm_fn = getattr(eng, "cached_chip0_hbm_gib", None)
    refresh_hbm_fn = getattr(eng, "maybe_refresh_cached_hbm", None)
    if callable(cached_hbm_fn):
        try:
            val = float(cached_hbm_fn())
        except Exception:
            val = 0.0
        if val > 0.0 or not callable(refresh_hbm_fn):
            services.counters.hbm_seeded = True
            services.counters.seeded_hbm_gib = val
            return val
    if services.counters.hbm_seeded or stalled:
        if callable(cached_hbm_fn):
            try:
                c_val = float(cached_hbm_fn())
                if c_val > 0.0:
                    services.counters.seeded_hbm_gib = c_val
            except Exception:
                pass
        return services.counters.seeded_hbm_gib
    services.counters.hbm_seeded = True
    if callable(refresh_hbm_fn):
        try:
            services.counters.seeded_hbm_gib = float(refresh_hbm_fn(min_interval_s=0.0))
            return services.counters.seeded_hbm_gib
        except Exception:
            pass
    devs = getattr(eng, "devices", None)
    if devs:
        m_fn = getattr(devs[0], "memory_stats", None)
        if callable(m_fn):
            try:
                st = m_fn() or {}
                if "bytes_in_use" in st:
                    gib = float(st["bytes_in_use"]) / (1024**3)
                    services.counters.seeded_hbm_gib = gib
                    try:
                        eng._cached_chip0_hbm_gib = gib
                    except Exception:
                        pass
            except Exception:
                pass
    return services.counters.seeded_hbm_gib


def _observe_dspark_window(services: ApiServices) -> None:
    eng_cur = getattr(services.runtime.scheduler, "engine", None)
    if eng_cur is not None:
        ds_steps_v = getattr(eng_cur, "dspark_steps", None)
        ds_acc_v = getattr(eng_cur, "dspark_accepted_total", None)
        if ds_steps_v is not None and ds_acc_v is not None:
            services.telemetry.dspark_window.observe_cumulative(int(ds_steps_v), int(ds_acc_v))
    split_src = getattr(services.runtime.scheduler, "dspark_split_totals", None)
    if split_src is None and eng_cur is not None:
        split_src = getattr(eng_cur, "dspark_split_totals", None)
    if split_src is not None:
        split_map = split_src() if callable(split_src) else split_src
        if isinstance(split_map, dict) and split_map:
            services.telemetry.dspark_window.observe_splits_cumulative(split_map, baseline_zero=True)


def _canary_gate_status(services: ApiServices) -> dict[str, Any]:
    return services.runtime.canary_gate.stats() if services.runtime.canary_gate is not None else {"enabled": False}


def _prefix_cache_stats_sync(engine: Any, default: Any = None) -> Any:
    stats = getattr(engine, "prefix_cache_stats", None)
    if not callable(stats):
        return default
    try:
        return stats(flush=False)
    except TypeError:
        return stats()


async def _prefix_cache_stats(engine: Any, default: Any = None) -> Any:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_METRICS_EXECUTOR, _prefix_cache_stats_sync, engine, default)


def _collect_metrics_snapshot(
    services: ApiServices, slo_since: float | None = None, timings_after: int | None = None,
) -> dict[str, Any]:
    eng = services.runtime.scheduler.engine
    _observe_dspark_window(services)
    ds_steps = int(getattr(eng, "dspark_steps", 0))
    ds_acc = int(getattr(eng, "dspark_accepted_total", 0))
    avg_acc = (ds_acc / ds_steps) if ds_steps > 0 else 0.0
    pc_stats = _prefix_cache_stats_sync(eng, {"enabled": False})
    status = services.runtime.scheduler.status()
    n_active, n_prefill, n_pending = status.active, status.prefilling, status.pending
    inflight, idle_s = services.telemetry.activity.snapshot(scheduler_busy=status.busy)
    dspark_win_stats = services.telemetry.dspark_window.stats()
    out_metrics: dict[str, Any] = {
        "model_id": services.config.model_id,
        "total_requests": services.telemetry.activity.total_requests,
        "total_prefill_tokens": int(getattr(eng, "total_prefill_tokens", 0)),
        "total_decode_tokens": int(getattr(eng, "total_decode_tokens", 0)),
        "by_client": services.telemetry.client_counters.snapshot(),
        "dspark_steps": ds_steps,
        "dspark_avg_accepted_per_step": round(avg_acc, 3),
        "window_dspark_avg_accepted": round(float(dspark_win_stats["window_dspark_avg_accepted"]), 4),
        "dspark_window": dspark_win_stats,
        "prefix_cache": pc_stats,
        "turn_token_cache": services.prompts.turn_token_cache.stats(),
        "auto_pin": {
            "pinned_count": len(services.prompts.auto_pin_detector.pinned),
            "tracked_prefixes": len(services.prompts.auto_pin_detector.occurrences),
        },
        "active_decode_sessions": n_active,
        "prefilling_sessions": n_prefill,
        "pending_requests": n_pending,
        "inflight_requests": inflight,
        "idle_seconds": idle_s,
        "draining": services.runtime.preempt_watcher.draining,
        "preempted": services.runtime.preempt_watcher.preempted,
        "boot_benchmark": services.runtime.boot_bench or {},
    }
    if services.config.min_message_input_tokens:
        # Served by the authenticated metrics route, never the public liveness response.
        devices = getattr(eng, "devices", ())
        out_metrics["deployment"] = {
            "instance": services.config.instance_id,
            "build_sha": services.config.build_sha,
            "model_id": services.config.model_id,
            "manifest_sha256": services.config.manifest_sha256,
            "tokenizer_sha256": services.config.tokenizer_sha256,
            "platform": devices[0].platform if devices else None,
            "device_kinds": [device.device_kind for device in devices],
            "auth_required": bool(services.config.api_key),
            "num_chips": len(devices),
            "kv_mode": getattr(eng, "global_kv_mode", None),
            "min_message_input_tokens": services.config.min_message_input_tokens,
            "dspark_enabled": services.runtime.scheduler.use_dspark,
            "stochastic_dspark": eng.supports_stochastic_dspark,
            "draft_depth": eng.draft_depth,
            "batch_depths": {
                str(bucket): eng.draft_k_for_batch(bucket)
                for bucket in getattr(eng, "BATCH_BUCKETS", ())
            },
        }
        out_metrics["message_window"] = {
            "count": services.counters.completed_message_count,
            "digest": f"{services.counters.completed_message_digest:064x}",
            "short_rejections": services.counters.rejected_short_messages,
            "scheduler_busy": status.busy,
        }
    ds_bucket = getattr(eng, "dspark_bucket_stats", None)
    if ds_bucket is not None:
        out_metrics["dspark_by_batch"] = ds_bucket() if callable(ds_bucket) else ds_bucket
    out_metrics["hang_watchdog"] = services.runtime.hang_watchdog.status()
    if services.runtime.background_warmer is not None:
        out_metrics["warmup"] = services.runtime.background_warmer.status()
        out_metrics["compile_cache_publication"] = services.runtime.background_warmer.publication_status()
    preempt_fn = getattr(services.runtime.scheduler, "preemption_stats", None)
    if callable(preempt_fn):
        out_metrics["live_preemption"] = preempt_fn()
    storm_fn = getattr(services.runtime.scheduler, "prefill_storm_stats", None)
    if callable(storm_fn):
        out_metrics["prefill_storm_guard"] = storm_fn()
    pld_fn = getattr(eng, "pld_stats", None)
    if callable(pld_fn):
        out_metrics["pld_drafter"] = pld_fn()
    out_metrics["max_context"] = services.config.max_context
    out_metrics["advertised_context"] = services.config.advertised_context
    out_metrics["compaction_self_heals"] = services.counters.compaction_self_heals
    out_metrics["proactive_compaction"] = services.prompts.proactive_compactor.stats()
    out_metrics["qos_shaper"] = services.policy.qos_shaper.stats()
    recorder = services.telemetry.flight_recorder
    out_metrics["flight_recorder"] = recorder.stats()
    if services.config.min_message_input_tokens and timings_after is not None:
        # Return only the fields required for the final client join, never tenant or request IDs.
        out_metrics["stream_timings"] = [
            {
                "tag": event["corr_id"],
                "completion_tokens": event["metrics"].get("completion_tokens"),
                **{key: event["metrics"][key] for key in STREAM_DETAIL_FIELDS if key in event["metrics"]},
                "temperature": event["metrics"].get("temperature"),
                "top_p": event["metrics"].get("top_p"),
            }
            for event in recorder.recent_events(
                kind="request_done", since_seq=timings_after, limit=out_metrics["flight_recorder"]["max_events"],
            )
            if "decoding_ms" in event["metrics"]
        ]
    out_metrics["block_dedup"] = services.prompts.block_deduplicator.stats()
    out_metrics["canary_gate"] = _canary_gate_status(services)
    out_metrics["numerical_canary"] = (
        services.runtime.numerical_canary.status() if services.runtime.numerical_canary is not None
        else {"enabled": False, "healthy": True}
    )
    out_metrics["quota_ledger"] = services.policy.quota_ledger.stats()
    out_metrics["prompt_cache_savings"] = services.telemetry.prompt_cache_savings.stats()
    out_metrics["pretokenization_guard"] = services.prompts.pretokenization_guard.stats()
    out_metrics["tool_loop_breaker"] = services.policy.tool_loop_breaker.stats()
    out_metrics["think_time_predictor"] = (
        pc_stats["think_time_predictor"]
        if isinstance(pc_stats, dict) and "think_time_predictor" in pc_stats
        else services.telemetry.think_time_predictor.stats()
    )
    out_metrics["offline_batches"] = services.batches.offline_batch_spooler.stats()
    out_metrics["responses_bridge"] = services.protocols.responses_bridge.stats()
    out_metrics["kv_page_directory"] = services.fleet.kv_page_directory.stats()
    out_metrics["count_tokens_planner"] = services.protocols.count_tokens_planner.stats()
    out_metrics["spot_evacuator"] = services.fleet.spot_evacuator.stats()
    out_metrics["idempotency"] = services.policy.idempotency_registry.stats()
    out_metrics["thinking_signatures"] = services.protocols.thinking_signature_codec.stats()
    out_metrics["tool_call_healer"] = services.policy.tool_call_healer.stats()
    out_metrics["qos_admission_queue"] = services.policy.qos_admission_queue.stats()
    out_metrics["tool_choice_governor"] = services.policy.tool_choice_governor.stats()
    out_metrics["rate_limiter"] = services.policy.rate_limiter.stats()
    out_metrics["logit_bias_compiler"] = services.policy.logit_bias_compiler.stats()
    out_metrics["trace_recorder"] = services.telemetry.trace_recorder.stats()
    out_metrics["deadline_propagator"] = services.policy.deadline_propagator.stats()
    out_metrics["compaction_advisor"] = services.prompts.compaction_advisor.stats()
    out_metrics["anthropic_doc_bridge"] = services.protocols.anthropic_doc_bridge.stats()
    out_metrics["message_canonicalizer"] = services.prompts.message_canonicalizer.stats()
    out_metrics["response_format"] = services.policy.response_format_coordinator.stats()
    out_metrics["sse_coalescer_policy"] = services.policy.sse_coalescer_policy.stats()
    draft_arb = getattr(eng, "draft_arbitrator", None)
    if draft_arb is not None:
        out_metrics["draft_arbitrator"] = draft_arb.stats()
    quest_cal = getattr(eng, "quest_budget_calibrator", None)
    if quest_cal is not None:
        out_metrics["quest_budget_calibrator"] = quest_cal.stats()
    kv_prec = getattr(eng, "kv_precision_router", None)
    if kv_prec is not None:
        out_metrics["kv_precision_router"] = kv_prec.stats()
    ici_mon = getattr(eng, "ici_straggler_monitor", None)
    if ici_mon is not None:
        out_metrics["ici_straggler"] = ici_mon.stats()
    warm_prio = getattr(eng, "warmup_prioritizer", None)
    if warm_prio is not None:
        out_metrics["warmup_prioritizer"] = warm_prio.stats()
    kv_scrub = getattr(eng, "kv_page_scrubber", None)
    if kv_scrub is not None:
        out_metrics["kv_page_scrubber"] = kv_scrub.stats()
    out_metrics["sse_coalesced_deltas"] = services.counters.sse_coalesces
    pf_plan_fn = getattr(services.runtime.scheduler, "prefill_planner_stats", None)
    if callable(pf_plan_fn):
        out_metrics["prefill_planner"] = pf_plan_fn()
    rep_fn = getattr(services.runtime.scheduler, "prefix_replayer_stats", None)
    if callable(rep_fn):
        out_metrics["prefix_replayer"] = rep_fn()
    disc_fn = getattr(services.runtime.scheduler, "disconnect_reclaimer_stats", None)
    if callable(disc_fn):
        out_metrics["disconnect_reclaimer"] = disc_fn()
    cl_gov_fn = getattr(services.runtime.scheduler, "closed_loop_governor_stats", None)
    if callable(cl_gov_fn):
        out_metrics["closed_loop_governor"] = cl_gov_fn()
    mem_gov = getattr(eng, "memory_governor", None)
    if mem_gov is not None and hasattr(mem_gov, "stats"):
        out_metrics["memory_governor"] = mem_gov.stats()
    warm_aud = getattr(eng, "warmup_auditor", None)
    if warm_aud is not None and hasattr(warm_aud, "coverage_report"):
        out_metrics["warmup_auditor"] = warm_aud.coverage_report()
    if services.fleet.kv_handoff is not None:
        out_metrics["kv_handoff"] = services.fleet.kv_handoff.stats()
    out_metrics["slo"] = services.telemetry.slo_recorder.snapshot(since=slo_since)
    return out_metrics


def register_diagnostics(app: FastAPI, services: ApiServices) -> None:
    @app.get("/health")
    async def health():
        t0 = time.perf_counter()
        eng = services.runtime.scheduler.engine
        status = services.runtime.scheduler.status()
        scheduler_alive = status.alive
        wd_status = services.runtime.hang_watchdog.status()
        watchdog_stalled = bool(wd_status["stalled"])
        watchdog_healthy = bool(wd_status["healthy"]) and scheduler_alive
        oldest_stalled = None
        sampler = getattr(services.runtime.scheduler, "oldest_request_progress", None)
        if callable(sampler):
            try:
                oldest_stalled = sampler()
            except Exception:
                oldest_stalled = None
        if oldest_stalled is None and isinstance(wd_status, dict):
            oldest_stalled = wd_status.get("oldest_stalled_request")
        # Lock-free cached HBM telemetry (seeded once on startup or first unstalled /health read;
        # NEVER calls devices[0].memory_stats() on steady-state or stalled /health polls).
        m_gib = _read_or_seed_chip0_hbm_gib(services, stalled=watchdog_stalled)
        last_tok_ts = services.counters.last_token_monotonic
        last_token_age_s: Optional[float] = (
            round(max(0.0, float(services.runtime.clock_fn()) - last_tok_ts), 3)
            if last_tok_ts is not None
            else None
        )
        n_active, n_prefill, n_pending = status.active, status.prefilling, status.pending
        inflight, idle_s = services.telemetry.activity.snapshot(scheduler_busy=status.busy)
        draining = services.runtime.preempt_watcher.draining
        preempted = services.runtime.preempt_watcher.preempted
        numerical_healthy = services.runtime.numerical_canary is None or bool(services.runtime.numerical_canary.healthy)
        rollout_verdict = services.runtime.canary_gate.verdict() if services.runtime.canary_gate is not None else None
        canary_healthy = numerical_healthy and (rollout_verdict is None or rollout_verdict.healthy)
        if watchdog_stalled:
            health_status = "stalled"
        elif draining:
            health_status = "draining"
        elif not scheduler_alive or not canary_healthy:
            health_status = "unhealthy"
        else:
            health_status = "ok"
        payload = {
            "status": health_status,
            "version": _TORAD_TPU_VERSION,
            "build_sha": _get_torad_tpu_build_sha(),
            "canary_healthy": canary_healthy,
            "mode": "tpu_v5p_direct_gguf_v3",
            "model_id": services.config.model_id,
            "num_chips": eng.num_chips,
            "dspark_enabled": services.runtime.scheduler.use_dspark,
            "stochastic_dspark": bool(getattr(eng, "supports_stochastic_dspark", False)),
            "default_temperature": services.config.default_temperature,
            "default_top_p": services.config.default_top_p,
            "active_decode_sessions": n_active,
            "prefilling_sessions": n_prefill,
            "pending_requests": n_pending,
            "inflight_requests": inflight,
            "idle_seconds": idle_s,
            "last_token_age_s": last_token_age_s,
            "draining": draining,
            "preempted": preempted,
            "scheduler_alive": scheduler_alive,
            "watchdog_healthy": watchdog_healthy,
            "watchdog_stalled": watchdog_stalled,
            "watchdog_phase": wd_status["phase"],
            "watchdog_stall_seconds": wd_status["stall_seconds"],
            "oldest_stalled_request": oldest_stalled,
            "max_context": services.config.max_context,
            "chip0_hbm_gib": round(m_gib, 2),
        }
        if services.runtime.background_warmer is not None:
            warmup = services.runtime.background_warmer.status()
            payload["warmup_stage"] = warmup["stage"]
            # Compiled programs serve this process; publication only shortens the next boot.
            payload["compilation_complete"] = warmup["compilation_complete"]
            payload["cache_publication_complete"] = warmup["cache_publication_complete"]
        if rollout_verdict is not None:
            payload["canary_gate"] = asdict(rollout_verdict)
        if not numerical_healthy and services.runtime.numerical_canary is not None:
            payload["numerical_canary"] = services.runtime.numerical_canary.status()
        proc_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload["server_process_ms"] = proc_ms
        status_code = 503 if (draining or watchdog_stalled or not scheduler_alive or not canary_healthy) else 200
        return JSONResponse(
            status_code=status_code,
            content=payload,
            headers={"X-Server-Process-Ms": f"{proc_ms:.3f}"},
        )

    @app.get("/metrics")
    async def metrics(request: Request, slo_since: float | None = None, timings_after: int | None = None):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(
            _METRICS_EXECUTOR,
            partial(_collect_metrics_snapshot, services, slo_since, timings_after),
        )
        proc_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload["server_process_ms"] = proc_ms
        return JSONResponse(content=payload, headers={"X-Server-Process-Ms": f"{proc_ms:.3f}"})
