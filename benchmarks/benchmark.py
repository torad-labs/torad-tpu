"""Benchmark simultaneous streaming /v1/messages through the in-process production ASGI app."""
from __future__ import annotations

import asyncio
import json
import math
import time

DEFAULT_LENGTHS = (250_000, 291_000)
DEFAULT_CLIENTS = (1, 4)


class CompileMeter:
    def __init__(self):
        self.count = 0
        self.seconds = 0.

    def observe(self, event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            self.count += 1
            self.seconds += seconds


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
        gaps = [(b-a)*1000 for times in self.times.values() for a, b in zip(times, times[1:])]
        return {"scheduler_itl_p95_ms":_pct(gaps),
                "decode_tok_s_per_stream":[(len(t)-1)/(t[-1]-t[0]) if t[-1]>t[0] else None
                                           for t in self.times.values()]}


async def _request(app, payload, start, clock):
    scope = {"type":"http", "asgi":{"version":"3.0", "spec_version":"2.4"},
             "http_version":"1.1", "method":"POST", "scheme":"http",
             "path":"/v1/messages", "raw_path":b"/v1/messages", "query_string":b"",
             "headers":[(b"content-type", b"application/json")], "server":("benchmark", 80),
             "client":("benchmark", 0), "root_path":""}
    sent = stopped = failed = False
    status = input_n = output_n = first = last = stop_reason = None
    cache_read = cache_created = 0
    buf = b""
    gaps = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type":"http.request", "body":payload, "more_body":False}
        await asyncio.Future()  # connected until StreamingResponse ends

    async def send(msg):
        nonlocal buf, status, stopped, failed, input_n, output_n, first, last, stop_reason, cache_read, cache_created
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
                usage = event["message"]["usage"]
                input_n = usage["input_tokens"]
                cache_read = usage.get("cache_read_input_tokens", 0)
                cache_created = usage.get("cache_creation_input_tokens", 0)
            elif typ == "message_delta":
                output_n = event["usage"]["output_tokens"]
                stop_reason = event["delta"]["stop_reason"]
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
    if status != 200 or failed or not stopped or input_n is None or output_n is None:
        raise RuntimeError(f"incomplete Messages stream (HTTP {status}, error_event={failed})")
    return {"input_tokens":input_n, "cache_read_input_tokens":cache_read,
            "cache_creation_input_tokens":cache_created, "rendered_input_tokens":input_n + cache_read + cache_created,
            "output_tokens":output_n, "stop_reason":stop_reason,
            "ttft_ms":None if first is None else (first-start)*1000,
            "request_ms":(clock()-start)*1000}, gaps


async def measure_wave(app, bodies, output_limit, meter, cache_counter, clock=time.perf_counter):
    # Same arrival time for all clients: CPU tokenization and admission queueing are user waits.
    payloads = [json.dumps({**b, "stream":True, "max_tokens":min(b.get("max_tokens", output_limit), output_limit)},
                           ensure_ascii=False).encode() for b in bodies]
    hits, count, seconds = cache_counter(), meter.count, meter.seconds
    start = clock()
    results = await asyncio.gather(*(_request(app, p, start, clock) for p in payloads), return_exceptions=True)
    elapsed = clock() - start
    for i, result in enumerate(results):
        if isinstance(result, BaseException):
            # No request text, generated content, file names or exception bodies in reports.
            raise RuntimeError(f"Messages request {i+1} failed ({type(result).__name__})") from result
    requests = [r for r, _ in results]
    tokens = sum(r["output_tokens"] for r in requests)
    rate = tokens / elapsed if elapsed else None
    ttfts = [r["ttft_ms"] for r in requests if r["ttft_ms"] is not None]
    return {"requests":requests, "ttft_p50_ms":_pct(ttfts, .5), "ttft_p95_ms":_pct(ttfts),
            "stream_gap_p95_ms":_pct([g for _, gaps in results for g in gaps]),
            "output_tokens":tokens, "wall_s":elapsed, "output_tok_s":rate,
            "matched_prefix_tokens":cache_counter()-hits, "compile_events":meter.count-count,
            "compile_or_load_s":meter.seconds-seconds,
            "steady_output_tok_s":rate if meter.count == count else None}


async def run_serving_matrix(engine, open_app, workloads, count_tokens, batches, output_limit, meter, page_size,
                             on_row=None, delivery=None, modes=("plain", "dspark")):
    """A workload yields one independent (cold body, extended body) per client."""
    report = {"cases":[], "skipped":[], "failures":[]}
    for name, get_pair, available in workloads:
        pairs, sizes = [], []
        for clients in batches:
            base = {"workload":name, "clients":clients}
            if available is not None and clients > available:
                report["skipped"].append({**base, "reason":"not enough independent capture pairs"})
                continue
            while len(pairs) < clients:
                pair = get_pair(len(pairs))
                pairs.append(pair)
                sizes.append(tuple(count_tokens(b) for b in pair))
            lengths = sizes[:clients]
            longest = max(max(s) for s in lengths)
            bound = resident_capacity(longest, output_limit, engine.global_kv_pages, engine.max_slots, page_size)
            base = {**base, "planned_input_tokens":lengths, "uniform_resident_capacity":bound}
            if longest + output_limit + 7 > engine.max_context or not bound:
                report["skipped"].append({**base, "reason":"one full request plus output and verify headroom does not fit"})
                continue
            for mode in modes:
                if mode == "dspark" and engine.dspark_weights is None:
                    report["skipped"].append({**base, "mode":mode, "reason":"no drafter loaded"})
                    continue
                for trial in (1, 2):
                    engine.clear_idle_prefix_cache()
                    compiled = False
                    async with open_app(mode) as app:
                        for idx, phase in enumerate(("cold", "followup")):
                            engine.peak_resident = 0
                            if delivery is not None:
                                delivery.times.clear()
                            try:
                                result = await measure_wave(app, [p[idx] for p in pairs[:clients]], output_limit, meter,
                                                            lambda:engine.prefix_cache_stats().get("matched_tokens", 0))
                            except RuntimeError as exc:
                                failure = {**base, "mode":mode, "phase":phase, "trial":trial, "failure":str(exc)}
                                report["failures"].append(failure)
                                if on_row:
                                    on_row(failure)
                                compiled = False
                                break  # a failed cold wave cannot seed a comparable follow-up
                            if delivery is not None:
                                result.update(delivery.metrics())
                            if [r["rendered_input_tokens"] for r in result["requests"]] != [s[idx] for s in lengths]:
                                raise RuntimeError("served input length differs from production-rendered workload")
                            row = {**base, "mode":mode, "phase":phase, "trial":trial,
                                   "peak_resident":engine.peak_resident, **result}
                            report["cases"].append(row)
                            if on_row:
                                on_row(row)
                            compiled |= bool(row["compile_events"])
                    if not compiled:
                        break
    return report
