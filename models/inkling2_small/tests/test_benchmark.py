"""Serving workload and measurement contracts (no weights or TPU required)."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark import (
    DEFAULT_LENGTHS,
    CompileMeter,
    measure_wave,
    resident_capacity,
)
from scripts.claude_code_workload import load_pair, source_pair


class ServingBenchmarkTests(unittest.TestCase):
    def test_long_defaults_leave_generation_room_and_do_not_promise_impossible_batches(self):
        self.assertEqual(DEFAULT_LENGTHS, (250_000, 291_000))
        self.assertEqual([resident_capacity(n, 256, 1280, 32, 1024) for n in DEFAULT_LENGTHS], [5, 4])

    def test_real_code_history_and_new_tool_result_not_identical_replay(self):
        def count(body):
            return len(json.dumps(body["messages"]))  # deterministic stand-in for tokenizer

        chunks = [(f"module{i}.py", f"def function{i}():\n    return {i}\n" * 20) for i in range(35)]
        cold, follow = source_pair(8000, 2, chunks, count)
        self.assertGreaterEqual(count(cold), 8000)
        self.assertGreater(count(follow), count(cold))
        self.assertEqual(cold["messages"], follow["messages"][:len(cold["messages"])])
        self.assertEqual(follow["messages"][-1]["content"][0]["type"], "tool_result")
        self.assertNotEqual(cold["system"], source_pair(8000, 1, chunks, count)[0]["system"])
        self.assertIn("input_schema", cold["tools"][0])

    def test_captures_are_grouped_by_real_cold_length_without_padding_or_reuse(self):
        from scripts.claude_code_workload import captured_workloads
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for n in (199999, 200000, 280003, 280004, 380001):
                path = Path(d) / f"{n}.json"
                messages = [{"role": "user", "content": str(n)}]
                body = {"messages": messages}
                path.write_text(json.dumps({"cold": body, "followup": {"messages": messages + [
                    {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}
                ]}}))
                paths.append(path)
            def count(body):
                return int(body["messages"][0]["content"])
            loads = captured_workloads(paths, [200000, 280000, 380000], count)
            self.assertEqual([available for _, _, available in loads], [1, 2, 1])
            self.assertEqual([[count(get(i)[0]) for i in range(n)] for _, get, n in loads],
                             [[200000], [280003, 280004], [380001]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                captured_workloads([paths[1], paths[1]], [200000], count)

    def test_capture_rejects_unrelated_turns(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pair.json"
            p.write_text(json.dumps({"cold":{"messages":[{"role":"user","content":"a"}]},
                                     "followup":{"messages":[{"role":"user","content":"b"}]}}))
            with self.assertRaisesRegex(ValueError, "history"):
                load_pair(p)

    def test_stream_times_visible_content_not_message_start_and_counts_terminal_usage(self):
        meter = CompileMeter()
        now = [0.]
        matched = [0]
        async def app(scope, receive, send):
            self.assertEqual(scope["path"], "/v1/messages")
            payload = json.loads((await receive())["body"])
            self.assertTrue(payload["stream"])
            self.assertEqual((payload["temperature"], payload["top_p"]), (0., 1.))
            await send({"type":"http.response.start","status":200})
            async def event(kind, **payload):
                data = ("event: "+kind+"\ndata: "+json.dumps({"type":kind, **payload})+"\n\n").encode()
                # Deliberately split frames between ASGI messages.
                for part in (data[:7], data[7:]):
                    await send({"type":"http.response.body","body":part,"more_body":True})
            # Anthropic reports disjoint uncached, newly cached, and cache-read inputs.
            await event("message_start", message={"usage":{"input_tokens":80,
                        "cache_creation_input_tokens":1024, "cache_read_input_tokens":248896}})
            now[0] += 4
            meter.observe("/jax/core/compile/backend_compile_duration", 1.)
            meter.observe("/jax/compilation_cache/cache_retrieval_time_sec", .3)
            for name in ("cache_hits", "cache_misses", "compile_requests_use_cache"):
                meter.observe_event("/jax/compilation_cache/" + name, backend="cpu")
            await event("content_block_delta", delta={"type":"thinking_delta","thinking":"working"})
            now[0] += .5
            await event("content_block_delta", delta={"type":"text_delta","text":"hello world"})
            now[0] += .5  # Terminal usage and stream close are not part of client decode.
            matched[0] += 248832
            await event("message_delta", usage={"output_tokens":7}, delta={"stop_reason":"end_turn"})
            await event("message_stop")
        result = asyncio.run(measure_wave(app, [{"messages":[]}], 256, meter, lambda: matched[0],
                                          clock=lambda: now[0]))
        req = result["requests"][0]
        self.assertEqual(req["input_tokens"], 80)
        self.assertEqual(req["rendered_input_tokens"], 250000)
        self.assertEqual(req["cache_read_input_tokens"], 248896)
        self.assertEqual(result["ttft_p95_ms"], 4000)
        self.assertEqual(result["stream_gap_p95_ms"], 500)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(req["decode_window_ms"], 500)
        self.assertEqual(req["tpot_ms"], 500 / 6)
        self.assertEqual(req["request_ms"], 5000)
        self.assertAlmostEqual(result["output_tok_s"], 7 / 5)
        self.assertEqual(result["aggregate_wall_output_tok_s"], 7 / 5)
        self.assertEqual(result["per_stream_wall_output_tok_s"], [7 / 5])
        self.assertEqual(result["per_stream_decode_tok_s"], [12])
        self.assertEqual(result["request_cache_read_tokens"], 248896)
        self.assertEqual(result["persistent_cache_hits"], 1)
        self.assertEqual(result["persistent_cache_misses"], 1)
        self.assertEqual(result["compile_requests_use_cache"], 1)
        self.assertEqual(result["cache_retrieval_seconds"], .3)
        self.assertEqual(result["matched_prefix_tokens"], 248832)
        self.assertEqual(result["compile_or_load_s"], 1)
        self.assertIsNone(result["steady_output_tok_s"])

    def test_production_only_matrix_never_runs_plain_decode(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        from scripts.benchmark import run_serving_matrix

        async def app(scope, receive, send):
            await receive()
            await send({"type": "http.response.start", "status": 200})
            for event in ({"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
                          {"type": "message_delta", "usage": {"output_tokens": 2}, "delta": {"stop_reason": "end_turn"}},
                          {"type": "message_stop"}):
                await send({"type": "http.response.body", "body":
                            ("data: " + json.dumps(event) + "\n\n").encode()})

        def open_app(mode):
            self.assertEqual(mode, "dspark")
            return nullcontext(app)

        engine = SimpleNamespace(global_kv_pages=10, max_slots=2, max_context=1024, dspark_weights=object(),
                                 clear_idle_prefix_cache=lambda: None, prefix_cache_stats=dict)
        report = asyncio.run(run_serving_matrix(engine, open_app, [("capture", lambda _: ({}, {}), 2)],
                                                lambda _: 20, [2], 4, CompileMeter(), 64, modes=["dspark"]))
        self.assertEqual([(r["phase"], r["output_tokens"]) for r in report["cases"]],
                         [("cold", 4), ("followup", 4)])
        self.assertFalse(report["failures"])

    def test_returned_speculative_tokens_are_not_counted_as_evenly_spaced(self):
        from scripts.benchmark import TokenDelivery
        delivery = TokenDelivery()
        for t in (1., 3., 3., 3.):
            delivery.emit("stream-a", t)
        metrics = delivery.metrics()
        self.assertEqual(metrics["scheduler_itl_p95_ms"], 2000)
        self.assertEqual(metrics["decode_tok_s_per_stream"], [1.5])
        delivery.emit("single-token", 0.)
        delivery.emit("stream-b", 2.)
        delivery.emit("stream-b", 5.)
        self.assertEqual(delivery.metrics()["scheduler_aggregate_decode_tok_s"], (3 + 1) / (5 - 1))

    def test_concurrent_requests_are_not_serialized_by_the_benchmark(self):
        async def run():
            arrived = 0
            ready = asyncio.Event()
            async def app(scope, receive, send):
                nonlocal arrived
                await receive()
                arrived += 1
                if arrived == 4:
                    ready.set()
                await ready.wait()
                await send({"type":"http.response.start", "status":200})
                for e in ({"type":"message_start","message":{"usage":{"input_tokens":291000}}},
                          {"type":"message_delta","usage":{"output_tokens":1},"delta":{"stop_reason":"end_turn"}},
                          {"type":"message_stop"}):
                    await send({"type":"http.response.body","body":("data: "+json.dumps(e)+"\n\n").encode()})
            return await measure_wave(app, [{}]*4, 32, CompileMeter(), lambda:0)
        row = asyncio.run(run())
        self.assertEqual(row["output_tokens"], 4)
        self.assertIsNone(row["ttft_p95_ms"])  # no visible delta, not a zero-latency response
        self.assertEqual(len(row["requests"]), 4)
        self.assertEqual(row["per_stream_decode_tok_s"], [None] * 4)
        self.assertTrue(all(r["tpot_ms"] is r["decode_window_ms"] is None for r in row["requests"]))
