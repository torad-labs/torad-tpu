"""Benchmark simultaneous streaming /v1/messages through the in-process production ASGI app."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import tempfile
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

from models.inkling2_small.serving.warmup_planner import (
    GREEDY_MAX_TEMPERATURE,
    decode_sampling_mode,
)

DEFAULT_LENGTHS = (250_000, 291_000)
DEFAULT_CLIENTS = (1, 4)


class CompileMeter:
    def __init__(self):
        self.count = 0
        self.seconds = 0.
        self.cache_hits = 0
        self.cache_misses = 0
        self.compile_requests_use_cache = 0
        self.cache_retrieval_seconds = 0.

    def observe_event(self, event, **metadata):
        if event == "/jax/compilation_cache/cache_hits":
            self.cache_hits += 1
        elif event == "/jax/compilation_cache/cache_misses":
            self.cache_misses += 1
        elif event == "/jax/compilation_cache/compile_requests_use_cache":
            self.compile_requests_use_cache += 1

    def observe(self, event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            self.count += 1
            self.seconds += seconds
        elif event == "/jax/compilation_cache/cache_retrieval_time_sec":
            self.cache_retrieval_seconds += seconds


def resident_capacity(prompt, output, pages, slots, page_size):
    # Up to seven uncommitted look-ahead positions in a verify-8 step.
    return min(slots, pages // math.ceil((prompt + output + 7) / page_size))


def _pct(xs, q=.95):
    return sorted(xs)[math.ceil(q * len(xs)) - 1] if xs else None


class TokenDelivery:
    """Benchmark-only scheduler timestamps; no token IDs or generated content retained."""
    def __init__(self):
        self.times = {}

    def emit(self, request_id, now):
        self.times.setdefault(request_id, []).append(now)

    def metrics(self):
        streams = self.times.values()
        gaps = [(b - a) * 1000 for times in streams for a, b in pairwise(times)]
        valid = [t for t in streams if len(t) >= 2]
        span = max(t[-1] for t in valid) - min(t[0] for t in valid) if valid else 0
        return {
            "scheduler_itl_p95_ms": _pct(gaps),
            "decode_tok_s_per_stream": [
                (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else None for t in streams
            ],
            "scheduler_aggregate_decode_tok_s": sum(len(t) - 1 for t in valid) / span if span > 0 else None,
        }


def resolve_request_sampling(body, *, default_temperature=0.0, override_temperature=None,
                             default_top_p=1.0, override_top_p=None) -> tuple[float, float, str]:
    def resolve(key, override, default):
        value = override if override is not None else body.get(key)
        return float(value if value is not None else default)

    temp = resolve("temperature", override_temperature, default_temperature)
    top_p = resolve("top_p", override_top_p, default_top_p)
    mode = "greedy" if temp <= GREEDY_MAX_TEMPERATURE else decode_sampling_mode([temp], [top_p])
    return temp, top_p, mode


def _wave_sampling(resolved):
    def uniform(values):
        return values[0] if len(set(values)) == 1 else list(values)

    temperatures, top_ps, modes = zip(*resolved, strict=True)
    return {"temperature": uniform(temperatures), "top_p": uniform(top_ps),
            "mode": modes[0] if len(set(modes)) == 1 else "mixed"}


async def _request(app, payload, start, clock):
    scope = {"type":"http", "asgi":{"version":"3.0", "spec_version":"2.4"},
             "http_version":"1.1", "method":"POST", "scheme":"http",
             "path":"/v1/messages", "raw_path":b"/v1/messages", "query_string":b"",
             "headers":[(b"content-type", b"application/json")], "server":("benchmark", 80),
             "client":("benchmark", 0), "root_path":""}
    sent = stopped = failed = False
    status = output_n = first = last = stop_reason = None
    usage = {}
    buf = b""
    gaps = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type":"http.request", "body":payload, "more_body":False}
        await asyncio.Future()  # connected until StreamingResponse ends

    async def send(msg):
        nonlocal buf, status, stopped, failed, output_n, first, last, stop_reason
        if msg["type"] == "http.response.start":
            status = msg["status"]
            return
        if status != 200:
            return
        buf += msg.get("body", b"")
        while b"\n\n" in buf:
            frame, buf = buf.split(b"\n\n", 1)
            data = b"\n".join(line[5:].lstrip() for line in frame.splitlines() if line.startswith(b"data:"))
            if not data:
                continue
            event = json.loads(data)
            typ = event.get("type")
            if typ == "message_start":
                usage.update(event["message"]["usage"])
            elif typ == "message_delta":
                # Start precedes admission. The terminal, cumulative usage knows the restored prefix.
                delta_usage = event.get("usage", {})
                usage.update(delta_usage)
                output_n = delta_usage.get("output_tokens", output_n)
                stop_reason = event.get("delta", {}).get("stop_reason", stop_reason)
            elif typ == "message_stop":
                stopped = True
            elif typ == "error":
                failed = True
            elif ((typ == "content_block_start" and event["content_block"].get("type") == "tool_use")
                  or (typ == "content_block_delta" and any(event["delta"].get(key)
                      for key in ("thinking", "text", "partial_json")))):
                now = clock()
                if first is None:
                    first = now
                if last is not None:
                    gaps.append((now - last) * 1000)
                last = now

    await app(scope, receive, send)
    end = clock()
    input_n = usage.get("input_tokens")
    if status != 200 or failed or not stopped or input_n is None or output_n is None:
        raise RuntimeError(f"incomplete Messages stream (HTTP {status}, error_event={failed})")
    cache_read = usage.get("cache_read_input_tokens", 0)
    cache_created = usage.get("cache_creation_input_tokens", 0)
    window = last - first if first is not None and last is not None and last > first and output_n > 1 else None
    return {
        "input_tokens": input_n, "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_created, "rendered_input_tokens": input_n + cache_read + cache_created,
        "output_tokens": output_n, "stop_reason": stop_reason,
        "ttft_ms": None if first is None else (first - start) * 1000,
        "request_ms": (end - start) * 1000,
        "decode_window_ms": window * 1000 if window else None,
        "tpot_ms": window * 1000 / (output_n - 1) if window else None,
        "per_stream_wall_tok_s": output_n / (end - start) if end > start else None,
        "per_stream_decode_tok_s": (output_n - 1) / window if window else None,
    }, gaps


async def measure_wave(app, bodies, output_limit, meter, cache_counter, clock=time.perf_counter, *,
                       default_temperature=0.0, override_temperature=None, default_top_p=1.0, override_top_p=None):
    # Same arrival time for all clients: CPU tokenization and admission queueing are user waits.
    resolved = [resolve_request_sampling(
        b, default_temperature=default_temperature, override_temperature=override_temperature,
        default_top_p=default_top_p, override_top_p=override_top_p,
    ) for b in bodies]
    sampling = _wave_sampling(resolved)
    payloads = [
        json.dumps({**b, "temperature": temp, "top_p": top_p, "stream": True,
                    "max_tokens": min(b.get("max_tokens", output_limit), output_limit)},
                   ensure_ascii=False).encode()
        for b, (temp, top_p, _) in zip(bodies, resolved, strict=True)
    ]
    hits, count, seconds = cache_counter(), meter.count, meter.seconds
    hits_m = getattr(meter, "cache_hits", 0)
    misses_m = getattr(meter, "cache_misses", 0)
    requests_m = getattr(meter, "compile_requests_use_cache", 0)
    retrieval_m = getattr(meter, "cache_retrieval_seconds", 0.)
    start = clock()
    results = await asyncio.gather(*(_request(app, p, start, clock) for p in payloads), return_exceptions=True)
    elapsed = clock() - start
    requests, stream_gaps = [], []
    for i, result in enumerate(results):
        if isinstance(result, tuple):
            request, gaps = result
            requests.append(request)
            stream_gaps.extend(gaps)
            continue
        # No request text, generated content, file names or exception bodies in reports.
        raise RuntimeError(f"Messages request {i+1} failed ({type(result).__name__})") from result
    tokens = sum(r["output_tokens"] for r in requests)
    rate = tokens / elapsed if elapsed > 0 else None
    ttfts = [r["ttft_ms"] for r in requests if r["ttft_ms"] is not None]
    return {
        "requests": requests, "ttft_p50_ms": _pct(ttfts, .5), "ttft_p95_ms": _pct(ttfts),
        "stream_gap_p95_ms": _pct(stream_gaps),
        "temperature": sampling["temperature"], "top_p": sampling["top_p"],
        "sampling_mode": sampling["mode"], "sampling": sampling,
        "output_tokens": tokens, "wall_s": elapsed, "output_tok_s": rate,
        "aggregate_wall_output_tok_s": rate,
        "per_stream_wall_output_tok_s": [r["per_stream_wall_tok_s"] for r in requests],
        "per_stream_decode_tok_s": [r["per_stream_decode_tok_s"] for r in requests],
        "request_cache_read_tokens": sum(r["cache_read_input_tokens"] for r in requests),
        "matched_prefix_tokens": cache_counter() - hits, "compile_events": meter.count - count,
        "compile_or_load_s": meter.seconds - seconds,
        "persistent_cache_hits": getattr(meter, "cache_hits", 0) - hits_m,
        "persistent_cache_misses": getattr(meter, "cache_misses", 0) - misses_m,
        "compile_requests_use_cache": getattr(meter, "compile_requests_use_cache", 0) - requests_m,
        "cache_retrieval_seconds": getattr(meter, "cache_retrieval_seconds", 0.) - retrieval_m,
        "steady_output_tok_s": rate if meter.count == count else None,
    }


def canonical_digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def compute_workload_digest(pairs, output_limit) -> str:
    # Preserve lane/turn order, but not transport identifiers or capture metadata.
    bodies = [[{k: v for k, v in body.items() if k not in ("request_id", "metadata", "stream")}
               for body in pair] for pair in pairs]
    return canonical_digest({"pairs": bodies, "output_limit": output_limit})


def compute_engine_config_digest(engine) -> str:
    abi_digest = getattr(getattr(engine, "abi_spec", None), "abi_digest", None)
    params = getattr(engine, "compile_cache_static_params", None)
    return canonical_digest({
        "abi": abi_digest() if callable(abi_digest) else None,
        "static_buffer_params": params() if callable(params) else None,
        "max_context": getattr(engine, "max_context", None),
        "max_slots": getattr(engine, "max_slots", None),
        "global_kv_pages": getattr(engine, "global_kv_pages", None),
        "dspark": getattr(engine, "dspark_weights", None) is not None,
        "tiered_kv": getattr(engine, "tiered_kv", None) is not None,
    })


def make_cell_key(*, workload_digest, model_revision, engine_config_digest, mode, concurrency,
                  sampling, trial, phase) -> tuple[str, dict[str, Any]]:
    fields = {
        "workload_digest": workload_digest, "model_revision": model_revision,
        "engine_config_digest": engine_config_digest, "mode": mode, "concurrency": concurrency,
        "sampling": sampling, "trial": trial, "phase": phase,
    }
    return canonical_digest(fields), fields


def write_report_atomic(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(report, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    # Persist the directory entries for the replacement and any newly created journal.
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class MatrixCheckpointStore:
    """Append the measurement before publishing the replaceable report snapshot."""

    def __init__(self, out_path: Path, *, resume: bool = True, metadata: dict[str, Any] | None = None):
        self.out_path = Path(out_path)
        self.sidecar = Path(f"{out_path}.jsonl")
        self.metadata = metadata or {}
        self.completed = {}
        self._snapshot_only = {}
        self._reset = not resume
        self._needs_newline = False
        if not resume:
            return
        if self.out_path.exists():
            try:
                data = json.loads(self.out_path.read_bytes())
            except (json.JSONDecodeError, UnicodeError):
                data = {}
            if isinstance(data, dict) and isinstance(data.get("cases"), list):
                for row in data["cases"]:
                    self._index(row)
                self._snapshot_only = self.completed.copy()
        if self.sidecar.exists():
            with self.sidecar.open("rb") as journal:
                for line in journal:
                    self._needs_newline = not line.endswith(b"\n")
                    try:
                        entry = json.loads(line)
                    except (json.JSONDecodeError, UnicodeError):
                        continue  # A preempted write can end mid-record or mid-codepoint.
                    if isinstance(entry, dict) and entry.get("record_type") == "case":
                        self._index(entry.get("record"))

    def _index(self, row):
        if isinstance(row, dict) and isinstance(row.get("cell_key"), str):
            self.completed[row["cell_key"]] = row
            self._snapshot_only.pop(row["cell_key"], None)

    def _append(self, kind=None, row=None):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.sidecar.open("w" if self._reset else "a", encoding="utf-8") as journal:
            if self._needs_newline:
                journal.write("\n")
            # A copied JSON report may be the only copy of cells not yet visited on resume.
            # Journal those before replacing it with a partial snapshot of this run.
            entries = [("case", saved) for saved in self._snapshot_only.values()]
            if kind is not None:
                entries.append((kind, row))
            for record_type, record in entries:
                journal.write(json.dumps({"record_type": record_type, "record": record}, sort_keys=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
        self._snapshot_only.clear()
        self._reset = self._needs_newline = False

    def save(self, report):
        if self._reset or self._snapshot_only:
            self._append()
        write_report_atomic(self.out_path, {**self.metadata, **report})

    def record(self, kind: str, row: dict[str, Any], report: dict[str, Any]) -> None:
        self._append(kind, row)
        if kind == "case":
            self._index(row)
        self.save(report)


def _clear_engine_cache_for_cold(engine):
    clear = engine.clear_idle_prefix_cache
    options = {"include_tiered_kv": True, "clear_autopinned": True}
    try:
        inspect.signature(clear).bind(**options)
    except (TypeError, ValueError):
        clear()
    else:
        clear(**options)


async def run_serving_matrix(
    engine, open_app, workloads, count_tokens, batches, output_limit, meter, page_size,
    on_row=None, delivery=None, modes=("plain", "dspark"), *, checkpoint_path=None, resume=True,
    default_temperature=0.0, override_temperature=None, default_top_p=1.0, override_top_p=None,
    model_revision="unknown", engine_config_digest=None, report_metadata=None,
):
    """Benchmark independent cold/extended turns. A saved measurement is not a resident prefix."""
    workloads, batches, modes = list(workloads), tuple(batches), tuple(modes)
    report = {**(report_metadata or {}), "cases": [], "skipped": [], "failures": []}
    store = MatrixCheckpointStore(checkpoint_path, resume=resume) if checkpoint_path is not None else None
    completed = store.completed if store else {}
    planned = 2 * len(workloads) * len(batches) * len(modes)
    config_digest = engine_config_digest or compute_engine_config_digest(engine)
    options: dict[str, Any] = {
        "default_temperature": default_temperature, "override_temperature": override_temperature,
        "default_top_p": default_top_p, "override_top_p": override_top_p,
    }

    def update_coverage():
        done = len(report["cases"])
        resumed = sum(r["resumed"] for r in report["cases"])
        report["coverage"] = {
            "planned_cells": planned, "completed_cells": done,
            "fresh_cells": done - resumed, "resumed_cells": resumed,
            "skipped_cells": 2 * len(report["skipped"]), "failed_cells": len(report["failures"]),
            "incomplete": bool(report["skipped"] or report["failures"] or done < planned),
        }

    def publish(kind, row):
        report[{"case": "cases", "skip": "skipped", "failure": "failures"}[kind]].append(row)
        update_coverage()
        if store:
            if row.get("resumed"):
                store.save(report)
            else:
                store.record(kind, row, report)
        if on_row and kind != "skip":
            on_row(row)

    async def measure(app, bodies, expected):
        engine.peak_resident = 0
        if delivery is not None:
            delivery.times.clear()
        result = await measure_wave(app, bodies, output_limit, meter,
                                    lambda: engine.prefix_cache_stats().get("matched_tokens", 0), **options)
        if delivery is not None:
            result.update(delivery.metrics())
        if [r["rendered_input_tokens"] for r in result["requests"]] != expected:
            raise RuntimeError("served input length differs from production-rendered workload")
        return result

    async def run_trial(base, waves, digest, mode, trial):
        nonlocal planned
        cells = {}
        for phase, bodies in waves.items():
            sampling = _wave_sampling([resolve_request_sampling(b, **options) for b in bodies])
            key, fields = make_cell_key(
                workload_digest=digest, model_revision=model_revision, engine_config_digest=config_digest,
                mode=mode, concurrency=base["clients"], sampling=sampling, trial=trial, phase=phase,
            )
            cells[phase] = {**base, "mode": mode, "trial": trial, "phase": phase,
                            "cell_key": key, "cell_key_fields": fields}

        cold = completed.get(cells["cold"]["cell_key"])
        followup = completed.get(cells["followup"]["cell_key"])
        compiled = False

        def finish(row):
            nonlocal compiled, planned
            compiled |= bool(row["compile_events"])
            # A compilation in either wave triggers a second *pair*, even after resume.
            if row["phase"] == "followup" and trial == 1 and compiled:
                planned += 2
            publish("case", row)

        if cold is not None and followup is not None:
            finish({**cold, "resumed": True})
            finish({**followup, "resumed": True})
            return compiled
        if cold is not None:
            finish({**cold, "resumed": True, "replayed_for_followup_kv_warmup": True})

        _clear_engine_cache_for_cold(engine)
        with open_app(mode) as app:
            replay = {}
            for idx, (phase, bodies) in enumerate(waves.items()):
                replaying = phase == "cold" and cold is not None
                try:
                    result = await measure(app, bodies, [s[idx] for s in base["planned_input_tokens"]])
                except RuntimeError as exc:
                    failure = cells["followup" if replaying else phase]
                    publish("failure", {**failure, "failure": str(exc), "cold_replay_failed": replaying})
                    return False  # A failed cold wave cannot seed a comparable follow-up.
                if replaying:
                    replay = {"cold_prefix_replayed": True, "cold_replay_wall_s": result["wall_s"]}
                    continue
                finish({**cells[phase], "peak_resident": engine.peak_resident, **result,
                        "resumed": False, "cold_prefix_replayed": False, **replay})
        return compiled

    update_coverage()
    if store:
        store.save(report)
    for name, get_pair, available in workloads:
        pairs, sizes = [], []
        for clients in batches:
            base = {"workload": name, "clients": clients}
            if available is not None and clients > available:
                for mode in modes:
                    publish("skip", {**base, "mode": mode, "reason": "not enough independent capture pairs"})
                continue
            while len(pairs) < clients:
                pair = get_pair(len(pairs))
                pairs.append(pair)
                sizes.append(tuple(count_tokens(b) for b in pair))
            lengths = sizes[:clients]
            longest = max(max(s) for s in lengths)
            bound = resident_capacity(longest, output_limit, engine.global_kv_pages, engine.max_slots, page_size)
            base = {**base, "planned_input_tokens": lengths, "uniform_resident_capacity": bound}
            if longest + output_limit + 7 > engine.max_context or not bound:
                for mode in modes:
                    publish("skip", {**base, "mode": mode,
                                     "reason": "one full request plus output and verify headroom does not fit"})
                continue
            digest = compute_workload_digest(pairs[:clients], output_limit)
            waves = {"cold": [p[0] for p in pairs[:clients]], "followup": [p[1] for p in pairs[:clients]]}
            for mode in modes:
                if mode == "dspark" and engine.dspark_weights is None:
                    publish("skip", {**base, "mode": mode, "reason": "no drafter loaded"})
                    continue
                if await run_trial(base, waves, digest, mode, trial=1):
                    await run_trial(base, waves, digest, mode, trial=2)
    return report
