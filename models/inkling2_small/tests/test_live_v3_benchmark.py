"""Serving workload and measurement contracts (no weights or TPU required)."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from scripts.live_v3_benchmark import CompileMeter, DEFAULT_LENGTHS, measure_wave, resident_capacity
from scripts.claude_code_workload import source_pair, load_pair


class ServingBenchmarkTests(unittest.TestCase):
    def test_long_defaults_leave_generation_room_and_do_not_promise_impossible_batches(self):
        self.assertEqual(DEFAULT_LENGTHS, (250_000, 291_000))
        self.assertEqual([resident_capacity(n, 256, 1280, 32, 1024) for n in DEFAULT_LENGTHS], [5, 4])

    def test_real_code_history_and_new_tool_result_not_identical_replay(self):
        count = lambda body: len(json.dumps(body["messages"]))  # deterministic stand-in for tokenizer
        chunks = [(f"module{i}.py", f"def function{i}():\n    return {i}\n" * 20) for i in range(35)]
        cold, follow = source_pair(8000, 2, chunks, count)
        self.assertGreaterEqual(count(cold), 8000)
        self.assertGreater(count(follow), count(cold))
        self.assertEqual(cold["messages"], follow["messages"][:len(cold["messages"])])
        self.assertEqual(follow["messages"][-1]["content"][0]["type"], "tool_result")
        self.assertNotEqual(cold["system"], source_pair(8000, 1, chunks, count)[0]["system"])
        self.assertIn("input_schema", cold["tools"][0])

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
            self.assertTrue(json.loads((await receive())["body"])["stream"])
            await send({"type":"http.response.start","status":200})
            async def event(kind, **payload):
                data = ("event: "+kind+"\ndata: "+json.dumps({"type":kind, **payload})+"\n\n").encode()
                # Deliberately split frames between ASGI messages.
                for part in (data[:7], data[7:]):
                    await send({"type":"http.response.body","body":part,"more_body":True})
            await event("message_start", message={"usage":{"input_tokens":250000}})
            now[0] += 4
            meter.observe("/jax/core/compile/backend_compile_duration", 1.)
            await event("content_block_delta", delta={"type":"thinking_delta","thinking":"working"})
            now[0] += .5
            await event("content_block_delta", delta={"type":"text_delta","text":"hello world"})
            matched[0] += 248832
            await event("message_delta", usage={"output_tokens":7}, delta={"stop_reason":"end_turn"})
            await event("message_stop")
        result = asyncio.run(measure_wave(app, [{"messages":[]}], 256, meter, lambda: matched[0],
                                          clock=lambda: now[0]))
        self.assertEqual(result["ttft_p95_ms"], 4000)
        self.assertEqual(result["stream_gap_p95_ms"], 500)
        self.assertEqual(result["output_tokens"], 7)
        self.assertAlmostEqual(result["output_tok_s"], 7/4.5)
        self.assertEqual(result["matched_prefix_tokens"], 248832)
        self.assertEqual(result["compile_or_load_s"], 1)
        self.assertIsNone(result["steady_output_tok_s"])

    def test_returned_speculative_tokens_are_not_counted_as_evenly_spaced(self):
        from scripts.live_v3_benchmark import TokenDelivery
        delivery = TokenDelivery()
        for t in (1., 3., 3., 3.):
            delivery.emit("stream-a", t)
        metrics = delivery.metrics()
        self.assertEqual(metrics["scheduler_itl_p95_ms"], 2000)
        self.assertEqual(metrics["decode_tok_s_per_stream"], [1.5])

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
