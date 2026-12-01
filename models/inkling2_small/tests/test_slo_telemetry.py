"""$0 CPU tests for `slo_telemetry.py`.

Covers:
  1. `RollingSLORecorderV3` — exact quantile correctness, window expiry, cached vs cold
     TTFT buckets, Goodput SLO attainment, Jain's fairness index (incl. edge cases),
     thread-safe concurrent recording, `snapshot()` JSON-readiness, and
     `render_prometheus` text format.
  2. `DynamicInterleavePacerV3` — all regimes of the interleave controller.
  3. `MultiAgentTraceLoadgenV3` — deterministic trace generation, and end-to-end
     `run_asgi_replay` against a lightweight FastAPI streaming SSE stub for both
     the Anthropic and OpenAI protocols.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from models.inkling2_small.serving.slo_telemetry import (
    DynamicInterleavePacerV3,
    MultiAgentTraceLoadgenV3,
    RollingSLORecorderV3,
    _quantile,
)


def _clock():
    t = [1000.0]

    def tick() -> float:
        return t[0]

    def advance(dt: float) -> None:
        t[0] += dt

    return tick, advance


# ---------------------------------------------------------------------------
# 1. RollingSLORecorderV3
# ---------------------------------------------------------------------------
def test_quantile_exact():
    vals = [float(v) for v in range(1, 101)]  # 1..100
    assert _quantile(sorted(vals), 0.50) == 50.5
    assert _quantile(sorted(vals), 0.0) == 1.0
    assert _quantile(sorted(vals), 1.0) == 100.0
    assert _quantile([7.0], 0.5) == 7.0
    assert _quantile([], 0.5) == 0.0
    s = sorted(vals)
    assert _quantile(s, 0.95) == pytest.approx(95.05)


def test_record_and_snapshot_basic():
    clk, _ = _clock()
    rec = RollingSLORecorderV3(clock=clk)
    rec.record_request(tenant_id="a", ttft_ms=100.0, tpot_ms=10.0, max_itl_ms=20.0,
                       completion_tokens=10, prompt_tokens=100, now=1000.0)
    rec.record_request(tenant_id="a", ttft_ms=200.0, tpot_ms=20.0, max_itl_ms=30.0,
                       completion_tokens=20, prompt_tokens=200, cached_tokens=50, now=1001.0)
    snap = rec.snapshot(now=1002.0)
    assert snap["sample_count"] == 2
    assert snap["ttft_ms"]["p50"] == pytest.approx(150.0)
    assert snap["ttft_ms"]["count"] == 2
    assert snap["cached_ttft_ms"]["count"] == 1
    assert snap["cached_ttft_ms"]["p50"] == pytest.approx(200.0)
    assert snap["cold_ttft_ms"]["count"] == 1
    assert snap["completion_tokens"] == 30
    assert snap["prompt_tokens"] == 300
    assert snap["cached_tokens"] == 50
    assert 0.0 <= snap["jains_fairness_index"] <= 1.0


def test_window_expiry():
    clk, advance = _clock()
    rec = RollingSLORecorderV3(window_s=10.0, clock=clk)
    rec.record_request(ttft_ms=100.0, tpot_ms=10.0, max_itl_ms=0.0, now=1000.0)
    rec.record_request(ttft_ms=300.0, tpot_ms=30.0, max_itl_ms=0.0, now=1005.0)
    # advance past the first sample's TTL
    snap = rec.snapshot(now=1011.0)
    assert snap["sample_count"] == 1
    assert snap["ttft_ms"]["p50"] == pytest.approx(300.0)


def test_max_samples_cap():
    clk, _ = _clock()
    rec = RollingSLORecorderV3(max_samples=5, clock=clk)
    for i in range(10):
        rec.record_request(ttft_ms=float(i), tpot_ms=1.0, max_itl_ms=0.0, now=1000.0 + i)
    snap = rec.snapshot(now=1010.0)
    assert snap["sample_count"] == 5
    assert snap["ttft_ms"]["min"] == pytest.approx(5.0)


def test_goodput_good_and_bad():
    clk, _ = _clock()
    rec = RollingSLORecorderV3(clock=clk, ttft_slo_ms=1000.0, tpot_slo_ms=30.0, max_itl_slo_ms=200.0)
    # good
    rec.record_request(ttft_ms=500.0, tpot_ms=20.0, max_itl_ms=100.0,
                       completion_tokens=10, now=1000.0)
    # bad ttft
    rec.record_request(ttft_ms=5000.0, tpot_ms=20.0, max_itl_ms=100.0,
                       completion_tokens=10, now=1000.0)
    # bad tpot
    rec.record_request(ttft_ms=500.0, tpot_ms=50.0, max_itl_ms=100.0,
                       completion_tokens=10, now=1000.0)
    # bad itl
    rec.record_request(ttft_ms=500.0, tpot_ms=20.0, max_itl_ms=500.0,
                       completion_tokens=10, now=1000.0)
    snap = rec.snapshot(now=1001.0)
    assert snap["goodput"]["total_requests"] == 4
    assert snap["goodput"]["good_requests"] == 1
    assert snap["goodput"]["good_ratio"] == pytest.approx(0.25)
    assert snap["goodput"]["good_completion_tokens"] == 10
    assert snap["goodput"]["tokens_per_sec"] > 0.0


def test_jains_fairness_index_edges():
    j = RollingSLORecorderV3.compute_jains_fairness_index
    assert j([]) == 1.0
    assert j([0.0, 0.0, 0.0]) == 1.0
    assert j([5.0]) == 1.0
    assert j([2.0, 2.0, 2.0, 2.0]) == pytest.approx(1.0)
    assert j([1.0, 1.0, 1.0, 3.0]) == pytest.approx((6.0**2) / (4 * (1 + 1 + 1 + 9)))
    assert 0.0 <= j([100.0, 0.001]) <= 1.0


def test_jains_fairness_across_tenants():
    clk, _ = _clock()
    rec = RollingSLORecorderV3(clock=clk)
    # tenant a: big token counts; tenant b: tiny
    rec.record_request(tenant_id="a", ttft_ms=10.0, tpot_ms=5.0, max_itl_ms=5.0,
                       completion_tokens=100, now=1000.0)
    rec.record_request(tenant_id="b", ttft_ms=10.0, tpot_ms=5.0, max_itl_ms=5.0,
                       completion_tokens=1, now=1000.0)
    snap = rec.snapshot(now=1000.1)
    assert snap["jains_fairness_index"] < 0.9  # skewed
    assert set(snap["per_tenant"]) == {"a", "b"}
    assert snap["per_tenant"]["a"]["completion_tokens"] == 100


def test_thread_safe_concurrent_recording():
    rec = RollingSLORecorderV3()
    n = 4
    per = 50

    def worker():
        for _ in range(per):
            rec.record_request(ttft_ms=1.0, tpot_ms=1.0, max_itl_ms=1.0)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert rec.snapshot()["sample_count"] == n * per


def test_snapshot_is_json_serializable():
    import json as _json

    rec = RollingSLORecorderV3()
    rec.record_request(ttft_ms=1.0, tpot_ms=1.0, max_itl_ms=1.0, completion_tokens=1)
    blob = _json.dumps(rec.snapshot())
    assert "goodput" in blob and "jains_fairness_index" in blob


def test_render_prometheus():
    rec = RollingSLORecorderV3()
    rec.record_request(tenant_id="a", ttft_ms=100.0, tpot_ms=10.0, max_itl_ms=20.0,
                       completion_tokens=5, cached_tokens=2)
    text = rec.render_prometheus(extra_gauges={"inkling_custom": 42.0})
    assert "# HELP inkling_ttft_ms_p50" in text
    assert "# TYPE inkling_ttft_ms_p50 gauge" in text
    assert "inkling_jains_fairness_index" in text
    assert "inkling_tenant_goodput_ratio{tenant=\"a\"}" in text
    assert "inkling_custom 42.0" in text


# ---------------------------------------------------------------------------
# 2. DynamicInterleavePacerV3
# ---------------------------------------------------------------------------
def test_pacer_idle():
    p = DynamicInterleavePacerV3()
    assert p.recommend(max_itl_p95_ms=0.0, ttft_p95_ms=0.0, active_decodes=0, prefilling_count=3) == (0, p.max_prefill_budget)


def test_pacer_default_regime():
    p = DynamicInterleavePacerV3(base_decode_steps_per_prefill=2, base_prefill_budget=1024)
    assert p.recommend(max_itl_p95_ms=100.0, ttft_p95_ms=500.0, active_decodes=4, prefilling_count=1) == (2, 1024)


def test_pacer_protects_streaming_itl():
    p = DynamicInterleavePacerV3(base_decode_steps_per_prefill=2, base_prefill_budget=1024,
                                 min_prefill_budget=256, max_itl_slo_ms=250.0)
    steps, budget = p.recommend(max_itl_p95_ms=0.81 * 250.0, ttft_p95_ms=500.0,
                                active_decodes=4, prefilling_count=1)
    assert steps == 4
    assert budget == 512  # max(min=256, 1024 // 2)


def test_pacer_accelerates_queued_prefills():
    p = DynamicInterleavePacerV3(base_prefill_budget=1024, max_prefill_budget=4096)
    steps, budget = p.recommend(max_itl_p95_ms=0.3 * 250.0, ttft_p95_ms=500.0,
                                active_decodes=4, prefilling_count=3)
    assert steps == 1
    assert budget == 3072  # 1024 * min(4, 3)


def test_pacer_accelerate_capped_by_max_budget():
    p = DynamicInterleavePacerV3(base_prefill_budget=1024, max_prefill_budget=2500)
    steps, budget = p.recommend(max_itl_p95_ms=0.0, ttft_p95_ms=0.0,
                                active_decodes=2, prefilling_count=8)
    assert budget == 2500


def test_pacer_accelerate_needs_two_prefilling():
    p = DynamicInterleavePacerV3()
    # only one queued prefill -> stays at base even with low ITL
    assert p.recommend(max_itl_p95_ms=10.0, ttft_p95_ms=0.0, active_decodes=2, prefilling_count=1) == (
        p.base_decode_steps_per_prefill,
        p.base_prefill_budget,
    )


# ---------------------------------------------------------------------------
# 3. MultiAgentTraceLoadgenV3
# ---------------------------------------------------------------------------
def test_build_agent_traces_shapes():
    gen = MultiAgentTraceLoadgenV3()
    traces = gen.build_agent_traces(num_agents=2, turns_per_agent=3, seed=7)
    assert len(traces) == 6
    t00 = traces[0]
    assert t00["agent_id"] == 0
    assert t00["turn"] == 0
    assert t00["tenant_id"].startswith("interactive")
    assert t00["messages"][-1]["role"] == "user"
    assert len(traces[1]["messages"]) == len(t00["messages"]) + 2  # assistant + tool
    # shared system prefix across agents
    assert all(t["system"] == traces[0]["system"] for t in traces)
    assert all(len(t["tools"]) == 3 for t in traces)


def test_build_agent_traces_deterministic():
    gen = MultiAgentTraceLoadgenV3()
    a = gen.build_agent_traces(num_agents=2, turns_per_agent=2, seed=42)
    b = gen.build_agent_traces(num_agents=2, turns_per_agent=2, seed=42)
    assert a == b


def test_tenant_mix():
    gen = MultiAgentTraceLoadgenV3()
    traces = gen.build_agent_traces(num_agents=4, turns_per_agent=1, seed=0)
    tenants = {t["tenant_id"] for t in traces}
    assert any(t.startswith("interactive") for t in tenants)
    assert any(t.startswith("background") for t in tenants)


def _sse(lines: list[str]) -> bytes:
    return "".join(f"{l}\n" for l in lines).encode()


def _make_anthropic_stub() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/messages")
    async def messages():  # noqa: ANN202
        async def body():
            yield _sse([
                'event: message_start',
                f'data: {json.dumps({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "usage": {"input_tokens": 321, "output_tokens": 0}}})}',
                '',
            ])
            for i in range(8):
                yield _sse([
                    'event: content_block_delta',
                    f'data: {json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"tok{i}"}})}',
                    '',
                ])
            yield _sse([
                'event: message_delta',
                f'data: {json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 8}})}',
                '',
                'event: message_stop',
                f'data: {json.dumps({"type": "message_stop"})}',
                '',
            ])

        return StreamingResponse(body(), media_type="text/event-stream")

    return app


def _make_openai_stub() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def completions():  # noqa: ANN202
        async def body():
            yield f"data: {json.dumps({'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'inkling2-small', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
            for i in range(8):
                yield f"data: {json.dumps({'id': 'chatcmpl-1', 'choices': [{'index': 0, 'delta': {'content': f'tok{i}'}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': 'chatcmpl-1', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 321, 'completion_tokens': 8, 'total_tokens': 329, 'prompt_tokens_details': {'cached_tokens': 300}}})}\n\n"
            yield b"data: [DONE]\n\n"

        return StreamingResponse(body(), media_type="text/event-stream")

    return app


def test_run_asgi_replay_anthropic():
    app = _make_anthropic_stub()
    gen = MultiAgentTraceLoadgenV3()
    traces = gen.build_agent_traces(num_agents=2, turns_per_agent=2, seed=1)
    recorder = RollingSLORecorderV3()
    result = asyncio.run(gen.run_asgi_replay(app, traces, protocol="anthropic", concurrency=2, recorder=recorder))
    assert result["requests"] == 4
    assert result["total_completion_tokens"] == 32
    assert result["ttft_ms"]["p50"] >= 0.0
    assert recorder.snapshot()["sample_count"] == 4
    assert all("tpot_ms" in r for r in result["traces"])


def test_run_asgi_replay_openai():
    app = _make_openai_stub()
    gen = MultiAgentTraceLoadgenV3()
    traces = gen.build_agent_traces(num_agents=2, turns_per_agent=2, seed=1)
    recorder = RollingSLORecorderV3()
    result = asyncio.run(gen.run_asgi_replay(app, traces, protocol="openai", concurrency=2, recorder=recorder))
    assert result["requests"] == 4
    assert result["total_completion_tokens"] == 32
    snap = recorder.snapshot()
    assert snap["sample_count"] == 4
    assert snap["cached_tokens"] == 4 * 300


def test_jains_and_quantile_sanity():
    # guard against degenerate quantile regressions
    vals = [1, 2, 3, 4]
    assert _quantile(sorted(vals), 0.5) == pytest.approx(2.5)
    assert math.isclose(RollingSLORecorderV3.compute_jains_fairness_index([1, 1, 1, 1]), 1.0)
