"""Optional CPU integration: exact production tokenizer/renderer/HTTP/scheduler, no TPU weights.

Set INKLING_TEST_TOKENIZER to a public Inkling 2 Small tokenizer.json to run it.
"""
from tests.support.engines import NoPrefillReservations
import asyncio
from contextlib import asynccontextmanager
import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.getenv("INKLING_TEST_TOKENIZER"), "requires the published Inkling tokenizer")
class LongContextMessagesTests(unittest.TestCase):
    def test_public_source_reaches_both_long_contexts_through_messages(self):
        from tokenizers import Tokenizer
        from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
        from torad_tpu.api.app import build_v3_app
        from torad_tpu.api.media import _anthropic_to_openai_messages
        from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler
        from benchmarks.claude_code_workload import source_pair, stdlib_chunks
        from benchmarks.benchmark import CompileMeter, DEFAULT_LENGTHS, run_serving_matrix

        tokenizer = Tokenizer.from_file(os.environ["INKLING_TEST_TOKENIZER"])
        output_id = tokenizer.encode("Hello", add_special_tokens=False).ids[0]
        def count(body):
            msgs, tools, effort = _anthropic_to_openai_messages(body)
            return len(tokenizer.encode(render_inkling2_prompt(msgs, tools=tools, reasoning_effort=effort),
                                        add_special_tokens=False).ids)

        class DeviceStandIn(NoPrefillReservations):
            max_context, max_slots, global_kv_pages, dspark_weights = 294912, 4, 1280, None
            def __init__(self):
                self.sessions = {}
                self.clear_idle_prefix_cache()
            def clear_idle_prefix_cache(self):
                assert not self.sessions
                self.cached, self.hits = None, 0
            def prefix_cache_stats(self):
                return {"matched_tokens": self.hits}
            def begin_prefill(self, sid, prompt, **_options):
                n = 0
                for a, b in zip(self.cached or [], prompt):
                    if a != b:
                        break
                    n += 1
                self.hits += n // 1024 * 1024
                self.sessions[sid] = SimpleNamespace(token_ids=list(prompt))
                self.peak_resident = len(self.sessions)
            def prefill_one_chunk(self, sid, *, temperature, top_p, max_chunk_tokens=None):
                assert temperature == top_p == 1.0
                self.cached = self.sessions[sid].token_ids
                return len(self.cached), output_id
            def decode_step_plain(self, sids, anchors, *, temperatures, top_ps):
                return [output_id] * len(sids)
            def close_session(self, sid, *, commit_turn=True):
                self.sessions.pop(sid, None)

        engine = DeviceStandIn()
        @asynccontextmanager
        async def open_app(mode):
            sched = AsyncLiveTPUv3Scheduler(engine, tokenizer, use_dspark=False)
            app = build_v3_app(sched, tokenizer, model_id="test", max_context=engine.max_context)
            async with app.router.lifespan_context(app):
                yield app

        chunks = stdlib_chunks()
        loads = [(str(n), lambda lane, n=n: source_pair(n, lane, chunks, count), None) for n in DEFAULT_LENGTHS]
        report = asyncio.run(run_serving_matrix(engine, open_app, loads, count, [1], 2, CompileMeter(), 1024))
        self.assertEqual(len(report["cases"]), 4)
        for row in report["cases"]:
            size = row["requests"][0]["input_tokens"]
            self.assertGreaterEqual(size, int(row["workload"]))
            self.assertLessEqual(size + 256 + 7, engine.max_context)
            self.assertEqual(row["output_tokens"], 2)
            self.assertIsNotNone(row["ttft_p95_ms"])
            if row["phase"] == "followup":
                self.assertGreater(row["matched_prefix_tokens"], 248000)
            else:
                self.assertEqual(row["matched_prefix_tokens"], 0)
            print(f"{row['workload']} {row['phase']} served_input_tokens={size}")
