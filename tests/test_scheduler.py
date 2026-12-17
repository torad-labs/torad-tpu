"""Unit tests for `v3_async_scheduler`: zero-executor SSE queues, off-thread detok, & HBM3 sizer."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from typing import Any, Optional, Sequence

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from tests.support.engines import NoPrefillReservations
from torad_tpu.scheduler.admission import KVPagePoolExhausted
from torad_tpu.scheduler.loop import (
    AsyncLiveTPUv3Scheduler,
    DualAsyncQueue,
    IncrementalTokenizerDecoder,
    aget_stream_item,
    compute_v3_hbm_kv_budget,
    recommend_global_kv_pages,
    resolve_stop_token_ids,
)


# ---------------------------------------------------------------------------
# Lightweight Fake Engine & Tokenizer Fixtures (Fast & Light on CPU)
# ---------------------------------------------------------------------------
class _CountingVocabTokenizer:
    """Tokenizer double counting `get_vocab()` calls and mapping integer IDs to pieces."""

    def __init__(self, pieces: Optional[dict[int, str]] = None, stop_id: int = 999) -> None:
        self.vocab_calls = 0
        self._stop_id = stop_id
        self._pieces = pieces or {}
        self._lock = threading.Lock()

    def get_vocab(self) -> dict[str, int]:
        with self._lock:
            self.vocab_calls += 1
        return {
            "<|content_model_end_sampling|>": self._stop_id,
            "<|endoftext|>": self._stop_id + 1,
        }

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._pieces.get(int(i), f"t{i} ") for i in ids)


class _NonWeakrefTokenizer:
    """C/Rust PyO3-like tokenizer without `__weakref__` slot (`weakref.ref` raises `TypeError`)."""

    __slots__ = ("vocab_calls", "_stop_id")

    def __init__(self, stop_id: int = 888) -> None:
        self.vocab_calls = 0
        self._stop_id = stop_id

    def get_vocab(self) -> dict[str, int]:
        self.vocab_calls += 1
        return {"<|content_model_end_sampling|>": self._stop_id}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(f"w{i} " for i in ids)


class _FakeSession:
    def __init__(self, sid: str, prompt_tokens: list[int]) -> None:
        self.session_id = sid
        self.token_ids: list[int] = []
        self.prefill_tokens: list[int] = list(prompt_tokens)
        self.prefill_pos: int = 0


class _ScriptedEngine(NoPrefillReservations):
    """Configurable CPU mock of `LiveTPUv3Engine` supporting DSpark bursts, plain decode, & chunked prefill."""

    def __init__(
        self,
        *,
        max_slots: int = 32,
        max_context: int = 8192,
        supports_stochastic_dspark: bool = True,
        burst_script: Optional[dict[int, list[list[int]]]] = None,
        first_tok_map: Optional[dict[int, int]] = None,
        default_burst: Optional[list[int]] = None,
    ) -> None:
        self.dspark_weights = object()
        self.draft_depth = 7
        self.max_slots = max_slots
        self.max_context = max_context
        self.supports_stochastic_dspark = supports_stochastic_dspark
        self.sessions: dict[str, _FakeSession] = {}
        self._burst_script = burst_script or {}
        self._first_tok_map = first_tok_map or {}
        self._default_burst = default_burst or [2, 3, 4, 5]
        self._step_cursor: dict[str, int] = {}
        self._prompt_tag: dict[str, int] = {}
        self.events: list[str] = []
        self.dspark_calls: int = 0
        self.plain_calls: int = 0
        self.fail_next_plain: bool = False
        self.starve_next_plain: Optional[str] = None
        self.slow_decode_ev: Optional[threading.Event] = None
        self.lock = threading.Lock()

    def begin_prefill(self, sid: str, prompt_tokens: list[int], **_options) -> _FakeSession:
        with self.lock:
            if len(self.sessions) >= self.max_slots:
                raise RuntimeError("All session slots are occupied")
            sess = _FakeSession(sid, prompt_tokens)
            self.sessions[sid] = sess
            self._step_cursor[sid] = 0
            self._prompt_tag[sid] = int(prompt_tokens[0]) if prompt_tokens else 0
            return sess

    def prefill_one_chunk(
        self, sid: str, *, temperature: float = 0.0, top_p: float = 1.0,
        max_chunk_tokens=None,
    ) -> tuple[int, Optional[int]]:
        del temperature, top_p
        with self.lock:
            sess = self.sessions[sid]
            rem = len(sess.prefill_tokens) - sess.prefill_pos
            chunk = min(512, rem, max_chunk_tokens or 512)
            sess.prefill_pos += chunk
            self.events.append(f"prefill:{sid}:{chunk}")
            if sess.prefill_pos < len(sess.prefill_tokens):
                return chunk, None
            sess.token_ids = list(sess.prefill_tokens)
            tag = self._prompt_tag[sid]
            first_tok = self._first_tok_map.get(tag, 1)
            return chunk, first_tok

    def decode_step_dspark(
        self,
        sids: list[str],
        ancs: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
    ) -> list[list[int]]:
        del temperatures, top_ps
        if self.slow_decode_ev is not None:
            self.slow_decode_ev.wait(timeout=1.0)
        with self.lock:
            self.dspark_calls += 1
            self.events.append(f"dspark:{len(sids)}")
            out: list[list[int]] = []
            for sid, anc in zip(sids, ancs):
                sess = self.sessions[sid]
                sess.token_ids.append(int(anc))
                tag = self._prompt_tag[sid]
                idx = self._step_cursor[sid]
                self._step_cursor[sid] = idx + 1
                script = self._burst_script.get(tag)
                if script is not None and idx < len(script):
                    burst = list(script[idx])
                else:
                    burst = list(self._default_burst)
                if len(burst) > 1:
                    sess.token_ids.extend(burst[:-1])
                out.append(burst)
            return out

    def decode_step_plain(
        self,
        sids: list[str],
        inps: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
        top_p: float = 0.95,
    ) -> list[int]:
        del temperatures, top_ps, top_p
        with self.lock:
            self.plain_calls += 1
            self.events.append(f"plain:{len(sids)}")
            if self.fail_next_plain:
                self.fail_next_plain = False
                raise RuntimeError("injected plain decode error")
            if self.starve_next_plain in sids:
                starved, self.starve_next_plain = self.starve_next_plain, None
                raise KVPagePoolExhausted([starved])
            out: list[int] = []
            for sid, inp in zip(sids, inps):
                self.sessions[sid].token_ids.append(int(inp))
                out.append(7)
            return out

    def close_session(self, sid: str, *, commit_turn=True) -> None:
        with self.lock:
            self.sessions.pop(sid, None)
            self._step_cursor.pop(sid, None)
            self._prompt_tag.pop(sid, None)


def test_accounting_remains_available_as_live_decode_finishes():
    decoding = threading.Event()
    release = threading.Event()

    class LastStep(_ScriptedEngine):
        def decode_step_plain(self, *args, **kwargs):
            decoding.set()
            assert release.wait(3)
            return super().decode_step_plain(*args, **kwargs)

    scheduler = AsyncLiveTPUv3Scheduler(LastStep(), _CountingVocabTokenizer(stop_id=999), use_dspark=False)
    try:
        rid, stream = scheduler.submit([42], max_tokens=2, temperature=0, top_p=1)
        assert decoding.wait(3)
        assert scheduler.pop_request_accounting(rid)["decoded_tokens"] == 1
        release.set()
        snapshot = scheduler.pop_request_accounting(rid)
        assert snapshot is not None and snapshot["decoded_tokens"] in (1, 2)
        while (item := stream.get(timeout=3)) is not None:
            assert "error" not in item
        final = scheduler.pop_request_accounting(rid)
        # A lookup that straddled retirement may already have taken the final record.
        assert (final or snapshot)["decoded_tokens"] == 2
        assert scheduler.pop_request_accounting(rid) is None
    finally:
        release.set()
        scheduler.stop()


@pytest.mark.parametrize("stop_during", ["open", "chunk"])
def test_stop_finishes_only_the_inflight_prefill_work(stop_during):
    started = threading.Event()
    release = threading.Event()

    def blocking(stage):
        if stage == stop_during:
            started.set()
            assert release.wait(3)

    class BusyEngine(_ScriptedEngine):
        def begin_prefill(self, *args, **kwargs):
            session = super().begin_prefill(*args, **kwargs)
            blocking("open")
            return session

        def prefill_one_chunk(self, *args, **kwargs):
            result = super().prefill_one_chunk(*args, **kwargs)
            blocking("chunk")
            return result

    engine = BusyEngine()
    scheduler = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(), use_dspark=False)
    try:
        rid, stream = scheduler.submit([42] * 1024, max_tokens=2, temperature=0, top_p=1)
        assert started.wait(3)
        scheduler.stop(timeout=0)
    finally:
        release.set()
        scheduler.stop(timeout=None)

    completed = 0 if stop_during == "open" else 512
    assert not scheduler.status().alive
    assert engine.events == ([] if not completed else [f"prefill:sess-{rid}:512"])
    assert not engine.sessions
    assert stream.get(timeout=1) is None
    assert scheduler.pop_request_accounting(rid)["device_prefilled_tokens"] == completed


def test_stop_during_admission_releases_followers_without_opening_more_sessions():
    opened = []
    notifications = []
    first_opened = threading.Event()
    release = threading.Event()

    class PausedOpen(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            opened.append(sid)
            first_opened.set()
            assert release.wait(3)
            return super().begin_prefill(sid, prompt_tokens, **options)

    engine = PausedOpen()
    with _manual_admission(engine) as scheduler:
        for tag in (1, 2):
            scheduler.submit(
                [tag], max_tokens=2, temperature=0, top_p=1, tenant_id="one",
                prefill_viability_check=lambda count, tag=tag: notifications.append((tag, count)),
            )
        worker = threading.Thread(target=scheduler._admit_pending)
        worker.start()
        try:
            assert first_opened.wait(3)
            scheduler.stop(timeout=0)
        finally:
            release.set()
            worker.join()
    assert len(opened) == 1
    assert not engine.sessions
    assert (2, -1) in notifications and (2, 0) not in notifications


def test_fatal_engine_error_ends_admitted_stream_and_refuses_new_work():
    class FailedDevice(_ScriptedEngine):
        def maybe_refresh_cached_hbm(self):
            raise RuntimeError("device unavailable")

    engine = FailedDevice()
    scheduler = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(stop_id=999), use_dspark=False)
    try:
        _, stream = scheduler.submit([42], max_tokens=1, temperature=0, top_p=1)
        error = stream.get(timeout=3)
        assert error["error_code"] == "scheduler_failed"
        assert stream.get(timeout=3) is None
        assert scheduler.status().stopping
        rejected = []
        _, late = scheduler.submit(
            [43], max_tokens=1, temperature=0, top_p=1, prefill_viability_check=rejected.append,
        )
        assert rejected == [-1]
        assert late.get(timeout=3)["error_code"] == "scheduler_stopped"
        assert late.get(timeout=3) is None
    finally:
        scheduler.stop()
    assert not scheduler.status().alive and not scheduler.status().detokenizer_alive
    assert not engine.sessions


@pytest.mark.parametrize(("first_token", "should_commit"), [(1, False), (999, True)], ids=["length", "eos"])
def test_forwarding_engine_receives_request_scope_and_prefill_budget(first_token, should_commit):
    """A wrapper with **kwargs must not lose tenant isolation, images or slicing."""
    seen = {}

    class WrappedEngine(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            seen["begin"] = options
            return super().begin_prefill(sid, prompt_tokens, **options)

        def prefill_one_chunk(self, sid, **options):
            seen["chunk"] = options
            return super().prefill_one_chunk(sid, **options)

        def close_session(self, sid, **options):
            seen["close"] = options
            super().close_session(sid, **options)

    engine = WrappedEngine(first_tok_map={1: first_token})
    sched = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(stop_id=999), use_dspark=False)
    spans = ((0, 1, object()),)
    hashes = (b"x" * 32,)
    try:
        _, out = sched.submit(
            [1] * 1024, max_tokens=1, temperature=0.5, top_p=0.8,
            tenant_id="tenant-a", precomputed_page_hashes=hashes, vision_spans=spans,
        )
        while (item := out.get(timeout=3)) is not None:
            assert "error" not in item
    finally:
        sched.stop()

    assert seen["begin"] == dict(tenant_id="tenant-a", precomputed_hashes=hashes, vision_spans=spans)
    assert seen["chunk"]["max_chunk_tokens"] > 0
    assert seen["close"]["commit_turn"] is should_commit


# ---------------------------------------------------------------------------
# 1. 64 Concurrent Async SSE Consumers (< 1s, ZERO `run_in_executor` Threads!)
# ---------------------------------------------------------------------------
def test_async_reader_can_drain_ready_items_without_skipping_the_terminal_result():
    from torad_tpu.scheduler.stream import AsyncTokenStream

    async def consume():
        output = AsyncTokenStream()
        for delta in ({"content": "first"}, {"content": "second"}, {"done": True}, None):
            output.put(delta)
        assert await output.aget() == {"content": "first"}
        assert output.qsize() == 3
        assert output.get_nowait() == {"content": "second"}
        assert await output.aget() == {"done": True}
        assert output.get_nowait() is None
        assert output.empty()

    asyncio.run(consume())


def test_64_concurrent_async_sse_consumers_zero_executor_threads():
    """64 concurrent SSE streams complete in < 1s with `loop.run_in_executor` strictly forbidden."""
    tok = _CountingVocabTokenizer(
        pieces={
            1: "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>tok1 ",
            2: "tok2 ",
            3: "tok3 ",
            4: "tok4 ",
            5: "tok5 ",
        }
    )
    eng = _ScriptedEngine(max_slots=32, default_burst=[2, 3, 4, 5])
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=32)

    async def _run_all() -> None:
        loop = asyncio.get_running_loop()

        def _forbid_executor(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("loop.run_in_executor must NEVER be called by async SSE consumers!")

        orig_run_in_exec = loop.run_in_executor
        loop.run_in_executor = _forbid_executor  # type: ignore[method-assign]
        try:
            t0 = time.perf_counter()

            async def _one_sse_client(client_idx: int) -> tuple[str, str, dict[str, Any]]:
                _, out_q = sched.submit(
                    [100 + client_idx, 200],
                    max_tokens=9,
                    temperature=1.0,
                    top_p=1.0,
                    loop=loop,
                )
                r_parts: list[str] = []
                c_parts: list[str] = []
                done_meta: dict[str, Any] = {}
                while True:
                    # Exercise both direct `out_q.aget()` and `aget_stream_item(out_q, loop)`
                    item = (
                        await out_q.aget()
                        if (client_idx % 2 == 0)
                        else await aget_stream_item(out_q, loop)
                    )
                    if item is None:
                        break
                    assert "error" not in item, f"Unexpected stream error: {item}"
                    if item.get("done"):
                        done_meta = item
                        continue
                    if item.get("reasoning"):
                        r_parts.append(item["reasoning"])
                    if item.get("content"):
                        c_parts.append(item["content"])
                return "".join(r_parts), "".join(c_parts), done_meta

            results = await asyncio.gather(*(_one_sse_client(i) for i in range(64)))
            elapsed = time.perf_counter() - t0
            assert elapsed < 1.0, f"64 concurrent SSE streams took {elapsed:.3f}s (expected < 1.0s)"

            for r_txt, c_txt, meta in results:
                assert r_txt == "plan"
                assert c_txt.startswith("tok1 tok2 tok3 ")
                assert meta.get("done") is True
                assert meta.get("finish_reason") == "length"
                assert meta.get("completion_tokens") == 9
        finally:
            loop.run_in_executor = orig_run_in_exec  # type: ignore[method-assign]

    try:
        asyncio.run(_run_all())
        assert len(eng.sessions) == 0
        assert sched.status().active == 0
        # Also verify synchronous `.get()` / `.get_nowait()` fallback compatibility on DualAsyncQueue
        dq = DualAsyncQueue()
        dq.put({"content": "sync-1"})
        dq.put(None)
        assert dq.get(timeout=1.0) == {"content": "sync-1"}
        assert dq.get_nowait() is None
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# 2. Off-Thread Detokenizer Exactness: UTF-8 Splits, Tool JSON, Stop Strings, Max Tokens, Cancel
# ---------------------------------------------------------------------------
def _build_bpe_test_tokenizer() -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    specials = [
        "<unk>",
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    ]
    # Minimal byte-level vocabulary (256 base bytes + specials + merges) so multi-byte UTF-8
    # emojis/CJK split across multiple byte-level tokens while covering all 256 UTF-8 bytes!
    trainer = BpeTrainer(
        vocab_size=320,
        special_tokens=specials,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tok.train_from_iterator(
        [
            "Hello world! Read path args name STOP START END",
            "🚀🔥🎉 café naïve 你好世界\n",
        ],
        trainer=trainer,
    )
    return tok


def _chunk_into_8(ids: list[int]) -> list[list[int]]:
    return [ids[i : i + 8] for i in range(0, len(ids), 8)]


def test_off_thread_detokenizer_utf8_tools_stop_strings_max_tokens_and_cancel():
    """Verify multi-byte UTF-8 splits, tool JSON, mid-burst `stop_strings`, `max_tokens`, & cancellation."""
    bpe_tok = _build_bpe_test_tokenizer()

    # Stream A (tag=10): Multi-byte UTF-8 split across tokens + `<|content_invoke_tool_json|>`
    raw_a = (
        "<|message_model|><|content_thinking|>Check 🚀你好 café<|end_message|>"
        "<|message_model|><|content_text|> opening file 🎉你好!<|end_message|>"
        '<|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{"path":" utf8_🚀.py"}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    ids_a = bpe_tok.encode(raw_a, add_special_tokens=False).ids

    # Stream B (tag=20): Mid-DSpark-8-token-burst `stop_strings` truncation + false-alarm prefix ("START")
    # Also append extra bursts AFTER `<<STOP>>` to prove post-stop tokens NEVER leak even across steps!
    raw_b = (
        "<|message_model|><|content_text|>Before START ok <<STOP>>LEAKED_SAME_BURST and LEAKED_NEXT_STEP"
        "<|end_message|><|content_model_end_sampling|>"
    )
    ids_b = bpe_tok.encode(raw_b, add_special_tokens=False).ids

    # Stream C (tag=30): Exact `max_tokens` cap mid-8-token-burst
    raw_c = "<|message_model|><|content_text|>" + ("alpha beta gamma " * 10) + "<|end_message|>"
    ids_c = bpe_tok.encode(raw_c, add_special_tokens=False).ids

    eng = _ScriptedEngine(
        max_slots=8,
        first_tok_map={10: ids_a[0], 20: ids_b[0], 30: ids_c[0], 40: ids_c[0]},
        burst_script={
            10: _chunk_into_8(ids_a[1:]),
            20: _chunk_into_8(ids_b[1:]) + [[ids_b[1]] * 8, [ids_b[1]] * 8],
            30: _chunk_into_8(ids_c[1:]),
            40: _chunk_into_8(ids_c[1:]) * 20,
        },
    )
    sched = AsyncLiveTPUv3Scheduler(eng, bpe_tok, use_dspark=True, max_batch_size=8)

    async def _collect(out_q: Any) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
        r_acc: list[str] = []
        c_acc: list[str] = []
        t_acc: list[dict[str, Any]] = []
        done_d: dict[str, Any] = {}
        while True:
            it = await out_q.aget()
            if it is None:
                break
            if it.get("done"):
                done_d = it
                continue
            if it.get("reasoning"):
                r_acc.append(it["reasoning"])
            if it.get("content"):
                c_acc.append(it["content"])
            if it.get("tool_calls"):
                t_acc.extend(it["tool_calls"])
        return "".join(r_acc), "".join(c_acc), t_acc, done_d

    async def _run_cases() -> None:
        loop = asyncio.get_running_loop()

        # Case A: UTF-8 splits + tool call JSON
        _, qa = sched.submit([10], max_tokens=512, temperature=1.0, top_p=1.0, loop=loop)
        r_a, c_a, tc_a, done_a = await _collect(qa)
        assert "\ufffd" not in r_a and "\ufffd" not in c_a
        assert r_a == "Check 🚀你好 café"
        assert c_a == " opening file 🎉你好!"
        assert len(tc_a) == 1
        assert tc_a[0]["function"]["name"] == "Read"
        assert json.loads(tc_a[0]["function"]["arguments"]) == {"path": " utf8_🚀.py"}
        assert done_a["finish_reason"] == "tool_calls"
        assert done_a["completion_tokens"] == len(ids_a)

        # Case B: `stop_strings=("<<STOP>>", "<<OTHER>>")` mid-8-token burst
        _, qb = sched.submit(
            [20],
            max_tokens=512,
            temperature=1.0,
            top_p=1.0,
            stop_strings=("<<STOP>>", "<<OTHER>>"),
            loop=loop,
        )
        _, c_b, _, done_b = await _collect(qb)
        assert c_b == "Before START ok ", f"Stop-string truncation leaked content: {c_b!r}"
        assert "<<STOP>>" not in c_b and "LEAKED" not in c_b
        assert done_b["finish_reason"] == "stop"
        assert done_b["completion_tokens"] < len(ids_b)

        # Case C: Exact `max_tokens=11` cap mid-burst
        _, qc = sched.submit([30], max_tokens=11, temperature=1.0, top_p=1.0, loop=loop)
        _, c_c, _, done_c = await _collect(qc)
        assert c_c != ""
        assert done_c["finish_reason"] == "length"
        assert done_c["completion_tokens"] == 11

        # Case D: Mid-stream request cancellation frees session slot & terminates queue promptly
        cancel_ev = threading.Event()
        _, qd = sched.submit(
            [40], max_tokens=500, temperature=1.0, top_p=1.0, loop=loop, cancelled=cancel_ev
        )
        first_item = await asyncio.wait_for(qd.aget(), timeout=2.0)
        assert first_item is not None
        gate = threading.Event()
        eng.slow_decode_ev = gate
        cancel_ev.set()
        gate.set()
        eng.slow_decode_ev = None
        while (await asyncio.wait_for(qd.aget(), timeout=2.0)) is not None:
            pass
        assert len(eng.sessions) == 0

        # Case E: Pre-admission cancellation immediately emits None without leaking slots
        pre_cancel = threading.Event()
        pre_cancel.set()
        _, qe = sched.submit(
            [40], max_tokens=32, temperature=1.0, top_p=1.0, loop=loop, cancelled=pre_cancel
        )
        assert (await asyncio.wait_for(qe.aget(), timeout=2.0)) is None
        assert len(eng.sessions) == 0

    try:
        asyncio.run(_run_cases())
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# 3. `tokenizer.get_vocab()` Called At Most ONCE Across 50+ Requests
# ---------------------------------------------------------------------------
def test_tokenizer_get_vocab_called_at_most_once_across_50_requests():
    """Verify per-tokenizer stop-ID caching prevents 201K-entry `get_vocab()` copies per request."""
    tok_py = _CountingVocabTokenizer()
    eng = _ScriptedEngine(max_slots=16, default_burst=[2, 3, 999])
    sched = AsyncLiveTPUv3Scheduler(eng, tok_py, use_dspark=True, max_batch_size=16)

    async def _run_50() -> None:
        loop = asyncio.get_running_loop()
        queues = [
            sched.submit([i + 1], max_tokens=16, temperature=1.0, top_p=1.0, loop=loop)[1]
            for i in range(50)
        ]
        for q in queues:
            while (await q.aget()) is not None:
                pass

    try:
        asyncio.run(_run_50())
        # Also construct 50 standalone IncrementalTokenizerDecoders without passing `stop_ids`
        for _ in range(50):
            dec = IncrementalTokenizerDecoder(tok_py)
            assert 999 in dec.stop_ids
        assert tok_py.vocab_calls == 1, (
            f"Expected tokenizer.get_vocab() called at most ONCE, got {tok_py.vocab_calls}"
        )

        # Also verify non-weakrefable C/Rust PyO3-style tokenizer (`__slots__ = (...)`)
        tok_rust_like = _NonWeakrefTokenizer(stop_id=777)
        for _ in range(50):
            sids = resolve_stop_token_ids(tok_rust_like)
            dec_r = IncrementalTokenizerDecoder(tok_rust_like)
            assert sids == frozenset({777}) and 777 in dec_r.stop_ids
        assert tok_rust_like.vocab_calls == 1
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# 4. Adaptive Prefill Budget, Multi-Prompt Coalescing, & Error Survival
# ---------------------------------------------------------------------------
def test_adaptive_prefill_budget_coalescing_and_error_recovery():
    """Verify idle vs active prefill token budgets, `prefill_batched_chunks`, & decode error isolation."""
    tok = _CountingVocabTokenizer()
    eng = _ScriptedEngine(max_slots=8, supports_stochastic_dspark=False)
    sched = AsyncLiveTPUv3Scheduler(
        eng,
        tok,
        use_dspark=True,
        max_batch_size=8,
        prefill_token_budget=512,
        idle_prefill_token_budget=2048,
    )

    try:
        # 1. Error recovery on decode failure + sync `.get()` drop-in compatibility
        eng.fail_next_plain = True
        _, q_err = sched.submit([1, 2], max_tokens=4, temperature=0.6, top_p=0.9)
        err_items = []
        while (it := q_err.get(timeout=2.0)) is not None:
            err_items.append(it)
        assert any("error" in x for x in err_items)
        status = sched.status()
        assert status.alive and status.detokenizer_alive

        # 2. Active decode interleaving: 2048-tok prefill runs 512-tok chunks interleaved with decode!
        eng.events.clear()
        gate = threading.Event()
        eng.slow_decode_ev = gate
        _, q_short = sched.submit([1, 2, 3], max_tokens=20, temperature=0.0, top_p=1.0)
        assert q_short.get(timeout=2.0) is not None
        _, q_long = sched.submit([7] * 2048, max_tokens=2, temperature=0.0, top_p=1.0)
        gate.set()
        eng.slow_decode_ev = None
        for q_cur in (q_short, q_long):
            while q_cur.get(timeout=3.0) is not None:
                pass
        p_idxs = [i for i, e in enumerate(eng.events) if e.endswith(":512")]
        d_idxs = [i for i, e in enumerate(eng.events) if e.startswith("dspark:")]
        assert len(p_idxs) == 4
        assert any(p_idxs[0] < d < p_idxs[-1] for d in d_idxs)

        # 3. Optional `prefill_batched_chunks` hook coalesces multiple waiting prefills together!
        batched_calls: list[list[str]] = []

        def _prefill_batched(
            sids: list[str], *, temperatures: list[float], top_ps: list[float]
        ) -> list[tuple[int, Optional[int]]]:
            assert len(temperatures) == len(sids) and len(top_ps) == len(sids)
            batched_calls.append(list(sids))
            return [
                eng.prefill_one_chunk(sid, temperature=t, top_p=p)
                for sid, t, p in zip(sids, temperatures, top_ps)
            ]

        eng.prefill_batched_chunks = _prefill_batched  # type: ignore[attr-defined]
        # Hold scheduler briefly on a slow decode so 3 prefills queue up simultaneously
        gate2 = threading.Event()
        eng.slow_decode_ev = gate2
        _, q_hold = sched.submit([1, 2], max_tokens=6, temperature=0.0, top_p=1.0)
        assert q_hold.get(timeout=2.0) is not None
        waiters = [
            sched.submit([9] * 64, max_tokens=2, temperature=0.0, top_p=1.0)[1]
            for _ in range(3)
        ]
        time.sleep(0.02)
        gate2.set()
        eng.slow_decode_ev = None
        for q_w in [q_hold, *waiters]:
            while q_w.get(timeout=3.0) is not None:
                pass
        assert any(len(c) >= 2 for c in batched_calls), (
            f"Expected coalesced batched prefill call with >= 2 sessions, got {batched_calls}"
        )
    finally:
        sched.stop()


def test_one_page_starved_session_does_not_fail_its_batch():
    tok = _CountingVocabTokenizer()
    eng = _ScriptedEngine(max_slots=8, supports_stochastic_dspark=False)
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    try:
        gate = threading.Event()
        eng.slow_decode_ev = gate
        req_a, q_a = sched.submit([1, 2], max_tokens=6, temperature=0.0, top_p=1.0)
        _, q_b = sched.submit([3, 4], max_tokens=6, temperature=0.0, top_p=1.0)
        eng.starve_next_plain = f"sess-{req_a}"
        gate.set()
        eng.slow_decode_ev = None

        items_a, items_b = [], []
        while (it := q_a.get(timeout=3.0)) is not None:
            items_a.append(it)
        while (it := q_b.get(timeout=3.0)) is not None:
            items_b.append(it)
        # The scripted engine can't be paused, so the starved stream alone gets the error.
        assert any("error" in x for x in items_a)
        assert not any("error" in x for x in items_b)
        assert any(x.get("done") for x in items_b)
        assert sched.status().alive
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# 5. Automatic HBM3 KV Pool Capacity Sizer (`recommend_global_kv_pages`)
# ---------------------------------------------------------------------------
class _MockDevice:
    def __init__(self, stats: Optional[dict[str, int]], *, raise_err: bool = False) -> None:
        self._stats = stats
        self._raise = raise_err

    def memory_stats(self) -> Optional[dict[str, int]]:
        if self._raise:
            raise RuntimeError("CPU device has no HBM stats")
        return self._stats


def test_recommend_global_kv_pages_exact_hbm3_byte_accounting():
    """Verify exact byte accounting on mock `v5p-8` HBM3 telemetry (`73.36 / 95.73 GiB` -> `>= 3,328` pages)."""
    gib = 1024**3
    limit_bytes = int(round(95.73 * gib))
    weights_bytes = int(round(73.36 * gib))

    dev_v5p = _MockDevice({"bytes_limit": limit_bytes, "bytes_in_use": weights_bytes})

    budget_i8 = compute_v3_hbm_kv_budget([dev_v5p], kv_dtype_bytes=1.0)
    # Exact SessionSlotStatesV3 at max_slots=32 (slot_table_size=33): 795,463,680 bytes (~0.741 GiB)
    assert budget_i8["slot_state_bytes"] == 795_463_680
    # Exact per-slot DSpark SWA-only state at max_slots=32 (Layer 2 is paged!): 138,851,328 bytes (~0.129 GiB)
    assert budget_i8["dspark_state_bytes"] == 138_851_328
    # Exact paged KV per-page bytes with compact 1x (8, 128) scale tiles:
    # main 8L INT8 (4,259,840) + DSpark Layer-2 INT8 (532,480) = 4,792,320 bytes
    assert budget_i8["bytes_per_page"] == 4_792_320

    pages_i8 = recommend_global_kv_pages([dev_v5p], kv_dtype_bytes=1.0)
    assert pages_i8 % 64 == 0
    assert 3584 <= pages_i8 <= 3904, f"Unexpected INT8 page recommendation: {pages_i8}"

    pages_i4 = recommend_global_kv_pages([dev_v5p], kv_dtype_bytes=0.5)
    assert pages_i4 % 64 == 0
    assert pages_i4 >= 5504, f"Unexpected INT4 page recommendation: {pages_i4}"
    assert pages_i4 > pages_i8

    # Also check with main + DSpark weights (~75.50 GiB in use -> 3,328 INT8 / 5,888 INT4 with reserve_xla_gib=4.5)
    dev_with_dspark_w = _MockDevice(
        {"bytes_limit": limit_bytes, "bytes_in_use": int(round(75.50 * gib))}
    )
    assert recommend_global_kv_pages([dev_with_dspark_w], kv_dtype_bytes=1.0) == 3328
    assert recommend_global_kv_pages([dev_with_dspark_w], kv_dtype_bytes=0.5) == 5888

    # Measured capacity is authoritative; tight telemetry never forces the fallback allocation.
    dev_tight = _MockDevice({"bytes_limit": limit_bytes, "bytes_in_use": int(round(92.0 * gib))})
    assert recommend_global_kv_pages([dev_tight], fallback_pages=1280) == 1

    # CPU / missing / raising `memory_stats()` cleanly returns `fallback_pages`
    assert recommend_global_kv_pages([], fallback_pages=1280) == 1280
    assert recommend_global_kv_pages([_MockDevice(None)], fallback_pages=1280) == 1280
    assert recommend_global_kv_pages([_MockDevice({})], fallback_pages=1280) == 1280
    assert recommend_global_kv_pages([_MockDevice(None, raise_err=True)], fallback_pages=1280) == 1280


def test_tpu_thread_zero_bubble_under_slow_detokenizer():
    """Verify TPU scheduler thread post-step stays in microseconds even when `tokenizer.decode` is slow."""

    class _SlowTokenizer(_CountingVocabTokenizer):
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            time.sleep(0.0002)  # 200 us per Rust decode call -> 16 * 8 * 200 us = 25.6 ms per step if sync!
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    slow_tok = _SlowTokenizer(
        pieces={1: "<|message_model|><|content_text|>a "}
    )
    eng = _ScriptedEngine(max_slots=16, default_burst=[2, 3, 4, 5, 6, 7, 8, 9])
    sched = AsyncLiveTPUv3Scheduler(eng, slow_tok, use_dspark=True, max_batch_size=16)

    async def _run_batch() -> None:
        loop = asyncio.get_running_loop()
        qs = [
            sched.submit([i + 1], max_tokens=25, temperature=1.0, top_p=1.0, loop=loop)[1]
            for i in range(16)
        ]
        for q in qs:
            while (await q.aget()) is not None:
                pass

    try:
        asyncio.run(_run_batch())
        assert sched.decode_steps_dispatched >= 3
        # Synchronous detokenization on the TPU thread would take >= 25,600 us; off-thread stays < 500 us!
        assert sched.last_host_post_step_us < 500.0, (
            f"TPU post-step bubble too large: {sched.last_host_post_step_us:.1f} us"
        )
    finally:
        sched.stop()


def test_srtf_prefill_priority_starvation_guard_and_cached_tokens():
    """Short prompts overtake long cold prefills (SRTF), starvation guard prevents indefinite skips, and cached_tokens propagates."""

    class _PrefixHitEngine(_ScriptedEngine):
        def __init__(self) -> None:
            super().__init__(max_slots=8, default_burst=[2, 3])

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_options) -> _FakeSession:
            sess = super().begin_prefill(sid, prompt_tokens)
            # Simulate a 2048-token prefix cache hit on tagged prompts starting with token 77
            if prompt_tokens and prompt_tokens[0] == 77 and len(prompt_tokens) > 2048:
                sess.prefill_pos = 2048
            return sess

    eng = _PrefixHitEngine()
    tok = _CountingVocabTokenizer(pieces={1: "<|message_model|><|content_text|>hi ", 2: "ok ", 3: "done"})
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=8)
    assert sched.active_decode_steps_per_prefill == 4

    try:
        # Hold scheduler briefly on a slow decode so a long (4096-tok) and short cached (2048 hit + 128 tail) queue together
        gate = threading.Event()
        eng.slow_decode_ev = gate
        _, q_hold = sched.submit([1, 2], max_tokens=2, temperature=1.0, top_p=1.0)
        assert q_hold.get(timeout=2.0) is not None

        sid_long, q_long = sched.submit([9] * 4096, max_tokens=2, temperature=1.0, top_p=1.0)
        sid_short, q_short = sched.submit([77] * 2176, max_tokens=2, temperature=1.0, top_p=1.0)
        time.sleep(0.02)
        gate.set()
        eng.slow_decode_ev = None

        short_done = None
        long_done = None
        while True:
            item = q_short.get(timeout=3.0)
            if item is None:
                break
            if item.get("done"):
                short_done = item
        while True:
            item = q_long.get(timeout=3.0)
            if item is None:
                break
            if item.get("done"):
                long_done = item
        while q_hold.get(timeout=3.0) is not None:
            pass

        assert short_done is not None and short_done["cached_tokens"] == 2048
        assert long_done is not None and long_done["cached_tokens"] == 0

        # Short cached job (128 remaining) must prefill BEFORE the 4096-token cold prompt finishes!
        first_short_pf = next(i for i, e in enumerate(eng.events) if e.startswith(f"prefill:sess-{sid_short}:"))
        last_long_pf = max(i for i, e in enumerate(eng.events) if e.startswith(f"prefill:sess-{sid_long}:"))
        assert first_short_pf < last_long_pf, f"Expected SRTF to run short cached prompt first: {eng.events}"
    finally:
        sched.stop()


@pytest.mark.parametrize("scenario", ["masked-eos", "failed-commit", "stop-in-flight"])
def test_scheduler_async_1step_pipelined_dspark_and_on_device_eos_commit_turn(scenario):
    """Scheduler pipelines 1 step ahead via submit_dspark_step_from_meta and preserves commit_turn on device EOS."""
    import numpy as np
    from torad_tpu.engine.pipeline import (
        dspark_meta_layout,
        make_batch_signature,
    )

    class _AsyncPipelinedEngine(_ScriptedEngine):
        def __init__(self, *, stop_tid: int = 99) -> None:
            super().__init__(max_slots=8, default_burst=[2, 3])
            self.stop_token_ids = (stop_tid,)
            self.draft_depth = 7
            self.supports_stochastic_dspark = True
            self.chained_calls = 0
            self.initial_calls = 0
            self.closed_commits: list[tuple[str, bool]] = []
            self._step_counter: dict[str, int] = {}

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_options) -> _FakeSession:
            sess = super().begin_prefill(sid, prompt_tokens)
            sess.page_table = [0, 1]  # 2048 tokens of pre-allocated page headroom
            return sess

        def close_session(self, sid: str, *, commit_turn: bool = True) -> None:
            self.closed_commits.append((sid, bool(commit_turn)))
            super().close_session(sid)

        def _make_step_outputs(self, sids: Sequence[str]):
            b = len(sids)
            emitted = np.zeros((b, 8), dtype=np.int32)
            n_acc = np.zeros((b,), dtype=np.int32)
            for i, sid in enumerate(sids):
                step_i = self._step_counter.get(sid, 0)
                self._step_counter[sid] = step_i + 1
                if step_i < 3:
                    emitted[i, 0] = 2
                    emitted[i, 1] = 3
                    n_acc[i] = 2
                else:
                    emitted[i, 0] = 2
                    emitted[i, 1] = self.stop_token_ids[0]
                    n_acc[i] = 2
            _, hdr = dspark_meta_layout(8)
            return emitted, n_acc, np.zeros((b, hdr + 2), dtype=np.int32)

        def submit_dspark_step(self, session_ids, anchor_tokens, *, temperatures=None, top_ps=None, top_p=0.95):
            self.initial_calls += 1
            n = len(session_ids)
            temps = list(temperatures) if temperatures is not None else [0.0] * n
            tps = list(top_ps) if top_ps is not None else [top_p] * n
            sig = make_batch_signature(
                mode="dspark",
                session_ids=session_ids,
                temperatures=temps,
                top_ps=tps,
                shared_p=0,
                b_pad=n,
                pb=2,
                verify_q=8,
            )
            em, na, nm = self._make_step_outputs(session_ids)
            if scenario == "stop-in-flight":
                dispatched.set()
                assert release.wait(3)
            return sig, em, na, nm

        def submit_dspark_step_from_meta(self, sig, meta_dev):
            self.chained_calls += 1
            return self._make_step_outputs(sig.session_ids)

        def commit_dspark_materialized(
            self, session_ids, anchor_tokens, emitted_tokens, *, b_pad=None, submitted_at=None,
        ):
            if scenario == "failed-commit":
                committed.extend(anchor_tokens)
                raise TypeError("commit failed after consuming anchors")
            for i, sid in enumerate(session_ids):
                em = emitted_tokens[i]
                if not em:
                    continue
                s = self.sessions.get(sid)
                if s is not None:
                    s.token_ids.append(int(anchor_tokens[i]))
                    if len(em) > 1:
                        s.token_ids.extend(int(t) for t in em[:-1])

        def submit_plain_step(self, session_ids, input_tokens, *, temperatures=None, top_ps=None, top_p=0.95):
            n = len(session_ids)
            temps = list(temperatures) if temperatures is not None else [0.0] * n
            tps = list(top_ps) if top_ps is not None else [top_p] * n
            sig = make_batch_signature(
                mode="plain",
                session_ids=session_ids,
                temperatures=temps,
                top_ps=tps,
                shared_p=0,
                b_pad=n,
                pb=2,
            )
            return sig, np.full((n,), 2, dtype=np.int32), np.zeros((n, 13), dtype=np.int32)

        def submit_plain_step_from_meta(self, sig, meta_dev):
            n = len(sig.session_ids)
            return np.full((n,), 2, dtype=np.int32), np.zeros((n, 13), dtype=np.int32)

        def commit_plain_materialized(self, session_ids, input_tokens, emitted_tokens):
            for i, sid in enumerate(session_ids):
                if not emitted_tokens[i]:
                    continue
                s = self.sessions.get(sid)
                if s is not None:
                    s.token_ids.append(int(input_tokens[i]))

    committed = []
    dispatched, release = threading.Event(), threading.Event()
    eng = _AsyncPipelinedEngine(stop_tid=99)
    tok = _CountingVocabTokenizer(
        pieces={
            1: "<|message_model|><|content_text|>",
            2: "hi ",
            3: "ok ",
            99: "<|content_model_end_sampling|>",
        },
        stop_id=99,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=8)
    try:
        _, q = sched.submit([1, 2], max_tokens=64, temperature=1.0, top_p=1.0)
        if scenario == "stop-in-flight":
            try:
                assert dispatched.wait(3)
                sched.stop(timeout=0)
            finally:
                release.set()
                sched.stop(timeout=None)
            assert eng.initial_calls == 1 and eng.chained_calls == 0
            assert not sched.status().in_flight and not eng.sessions
            assert [kept for _, kept in eng.closed_commits] == [False]
            return
        if scenario == "failed-commit":
            responses = list(iter(lambda: q.get(timeout=3.0), None))
            assert any(r.get("error") == "commit failed after consuming anchors" for r in responses)
            assert len(committed) == 1
            assert [kept for _, kept in eng.closed_commits] == [False]
            assert not eng.sessions
            return
        chunks: list[str] = []
        done_item = None
        while True:
            item = q.get(timeout=3.0)
            if item is None:
                break
            if item.get("content"):
                chunks.append(item["content"])
            if item.get("done"):
                done_item = item
        assert done_item is not None
        assert done_item["finish_reason"] == "stop"
        assert "".join(chunks) == "hi ok hi ok hi ok hi "
        # Must have chained multiple steps via submit_dspark_step_from_meta!
        assert eng.initial_calls == 1
        assert eng.chained_calls >= 3
        # Give scheduler thread a beat to flush deferred close after EOS
        deadline = time.monotonic() + 2.0
        while not eng.closed_commits and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(eng.closed_commits) == 1
        assert eng.closed_commits[0][1] is True  # on-device masked EOS keeps commit_turn=True!
        assert not sched.status().in_flight
    finally:
        sched.stop()


def test_http_health_idle_telemetry_and_gcp_preemption_draining():
    """Verify /health exposes inflight_requests, idle_seconds, and flips to 503 draining on GCP preemption."""
    from fastapi.testclient import TestClient
    from torad_tpu.api.app import build_v3_app

    eng = _ScriptedEngine(max_slots=4, default_burst=[2, 99])
    eng.num_chips = 4
    eng.devices = []
    tok = _CountingVocabTokenizer(
        pieces={1: "<|message_model|><|content_text|>", 2: "hello", 99: "<|content_model_end_sampling|>"}
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=4)
    fake_now = [1000.0]
    preempt_flag = [False]
    try:
        app = build_v3_app(
            sched,
            tok,
            model_id="Inkling-2-Small-Test",
            max_context=8192,
            enable_preemption_watcher=False,
            clock_fn=lambda: fake_now[0],
        )
        client = TestClient(app)
        r0 = client.get("/health")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["status"] == "ok"
        assert d0["inflight_requests"] == 0
        assert d0["idle_seconds"] == 0.0
        assert d0["draining"] is False
        assert d0["preempted"] is False

        # Advance virtual clock by 125.5s with no requests -> idle_seconds tracks cleanly,
        # and polling /health, /metrics, /v1/models NEVER resets idle_seconds!
        fake_now[0] += 125.5
        assert client.get("/v1/models").status_code == 200
        assert client.get("/metrics").status_code == 200
        r1 = client.get("/health")
        assert r1.status_code == 200
        assert r1.json()["idle_seconds"] == 125.5

        # Simulate GCP Spot 30-second preemption notice
        app.state.preemption_watcher.mark_draining(preempted=True)
        r2 = client.get("/health")
        assert r2.status_code == 503
        d2 = r2.json()
        assert d2["status"] == "draining"
        assert d2["draining"] is True
        assert d2["preempted"] is True

        # Brand-new inference POSTs get 503 immediately while draining
        r3 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        )
        assert r3.status_code == 503
        assert r3.json()["error"]["code"] == "preempting_draining"
    finally:
        sched.stop()


def test_http_context_overflow_payload_matches_splice_and_openai_parsers():
    """Verify 400 overflow payloads carry structured n_prompt_tokens/n_ctx + OpenAI/Anthropic parseable text."""
    import re
    from fastapi.testclient import TestClient
    from torad_tpu.api.app import build_v3_app

    eng = _ScriptedEngine(max_slots=4, default_burst=[2, 99])
    tok = _CountingVocabTokenizer(
        pieces={1: "<|message_model|><|content_text|>", 2: "ok", 99: "<|content_model_end_sampling|>"}
    )

    class _EncResult:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    tok.encode = lambda text, add_special_tokens=False: _EncResult(  # type: ignore[attr-defined]
        [2] * max(1, len(str(text).split()))
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=4)
    try:
        # Small max_context so any prompt overflows cleanly.
        app = build_v3_app(
            sched,
            tok,
            model_id="Inkling-2-Small-Test",
            max_context=4,
            enable_preemption_watcher=False,
        )
        client = TestClient(app)

        # OpenAI / LocalRuntimeReplies shape
        r_oa = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "one two three four five six"}], "max_tokens": 4},
        )
        assert r_oa.status_code == 400
        err_oa = r_oa.json()["error"]
        assert err_oa["type"] == "exceed_context_size_error"
        assert err_oa["code"] == "context_length_exceeded"
        assert err_oa["n_ctx"] == 4
        assert err_oa["n_prompt_tokens"] >= 4
        msg_oa = err_oa["message"]
        # Matches Splice OpenAiReplies.kt CONTEXT_LIMIT + INPUT_SIZE regexes
        assert re.search(r"(?i)maximum context length is\s*([\d,]{1,12})", msg_oa).group(1) == "4"
        assert int(re.search(r"(?i)messages resulted in\s+([\d,]{1,12})\s+tokens?", msg_oa).group(1)) == err_oa["n_prompt_tokens"]
        # Also matches Anthropic / Claude Code `N tokens > M` regex (strict `>`, never `>=`)
        m_gt = re.search(r"(?i)([\d,]{1,12})\s+tokens?\s*>\s*([\d,]{1,12})", msg_oa)
        assert m_gt is not None
        assert int(m_gt.group(1)) == err_oa["n_prompt_tokens"]
        assert int(m_gt.group(2)) == 3

        # Anthropic /v1/messages shape
        r_an = client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "one two three four five six"}], "max_tokens": 4},
        )
        assert r_an.status_code == 400
        err_an = r_an.json()["error"]
        assert err_an["type"] == "invalid_request_error"
        m_an = re.search(r"(?i)([\d,]{1,12})\s+tokens?\s*>\s*([\d,]{1,12})", err_an["message"])
        assert m_an is not None
        assert int(m_an.group(1)) >= 4
        assert int(m_an.group(2)) == 3
    finally:
        sched.stop()


def test_http_self_heals_compaction_overflow_and_advertises_landing_strip():
    """Verify /v1/models advertises 294912 under 327680 physical ceiling and compaction overruns self-heal."""
    from fastapi.testclient import TestClient
    from torad_tpu.api.app import build_v3_app

    eng = _ScriptedEngine(max_slots=4, default_burst=[2, 99])
    eng.num_chips = 4
    eng.devices = []
    tok = _CountingVocabTokenizer(
        pieces={1: "<|message_model|><|content_text|>", 2: "summary", 99: "<|content_model_end_sampling|>"}
    )

    class _EncResult:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    tok.encode = lambda text, add_special_tokens=False: _EncResult(  # type: ignore[attr-defined]
        [2] * max(1, len(str(text).split()))
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=4)
    try:
        # 1) 320K physical advertises 288K landing strip automatically
        app_320 = build_v3_app(
            sched,
            tok,
            model_id="Inkling-2-Small-Test",
            max_context=327_680,
            enable_preemption_watcher=False,
        )
        c320 = TestClient(app_320)
        models_d = c320.get("/v1/models").json()["data"][0]
        assert models_d["context_window"] == 294_912
        m320 = c320.get("/metrics").json()
        assert m320["max_context"] == 327_680
        assert m320["advertised_context"] == 294_912
        assert "prefill_storm_guard" in m320

        # 2) Small max_context=80: compaction prompt with 120 words self-heals by trimming oldest turns!
        app_small = build_v3_app(
            sched,
            tok,
            model_id="Inkling-2-Small-Test",
            max_context=80,
            enable_preemption_watcher=False,
        )
        cs = TestClient(app_small)
        r_cmp = cs.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "You are Claude Code."},
                    {"role": "user", "content": " ".join(["old_work"] * 60)},
                    {"role": "assistant", "content": " ".join(["old_ans"] * 60)},
                    {"role": "user", "content": "recent turn"},
                    {
                        "role": "user",
                        "content": "Your task is to create a detailed summary of the conversation so far.",
                    },
                ],
                "max_tokens": 8,
            },
        )
        assert r_cmp.status_code == 200, r_cmp.text
        assert cs.get("/metrics").json()["compaction_self_heals"] == 1
    finally:
        sched.stop()







@contextmanager
def _manual_admission(engine):
    """Drive individual scheduling ticks without competing with the live loop."""
    gate = threading.Event()

    class GatedScheduler(AsyncLiveTPUv3Scheduler):
        def _run_loop(self):
            gate.wait()
            super()._run_loop()

    sched = GatedScheduler(engine, _CountingVocabTokenizer(), use_dspark=False)
    try:
        yield sched
    finally:
        sched._stop_ev.set()
        gate.set()
        sched.stop()


def test_pending_snapshot_does_not_spend_the_last_slot_after_leader_leaves_prefill():
    engine = _ScriptedEngine(max_slots=1)
    engine.free_unpinned_page_count = 32
    engine.has_pending_snapshots = True
    engine.snapshot_pending = lambda h: h == b"copying"
    with _manual_admission(engine) as sched:
        for token, hashes in [(3, (b"first", b"copying")), (4, (b"other", b"ready"))]:
            sched.submit(
                [token] * 2300, max_tokens=1, temperature=0.0, top_p=1.0,
                precomputed_page_hashes=hashes, tenant_id="same",
            )
        sched._admit_pending()
        started, = engine.sessions.values()
        assert started.prefill_tokens[0] == 4


@pytest.mark.parametrize("paged", [False, True])
def test_synchronous_cache_fill_promotes_waiting_request_without_async_progress(paged, monkeypatch):
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache

    monkeypatch.setenv("TORAD_TPU_MAX_CONCURRENT_HEAVY_PREFILLS", "1")
    engine = _ScriptedEngine(max_slots=2, max_context=100_000)
    cache = engine.prefix_cache = V3PagePrefixCache(page_size=1024)
    engine.cache_progress = lambda: (0, 0)
    if paged:
        engine.free_unpinned_page_count = 256
    prompt = [8] * (64 * 1024 + 1)
    hashes = cache.compute_page_hashes(prompt)
    with _manual_admission(engine) as sched:
        sched.submit([9] * 73_728, max_tokens=1, temperature=0.0, top_p=1.0)
        sched._admit_pending()
        sched.submit(prompt, max_tokens=1, temperature=0.0, top_p=1.0)
        sched._admit_pending()
        assert len(engine.sessions) == 1
        for i, h in enumerate(hashes):
            cache.insert_or_pin_page(hashes[i - 1] if i else None, h, i)
        cache.set_snapshot(hashes[-1], BoundarySnapshot(boundary_tokens=64 * 1024))
        sched._note_capacity_wake()
        sched._admit_pending()
        assert len(engine.sessions) == 2


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("shared_pages, tail", [(2, 1), (2, 1024), (5, 17)])
def test_admission_saves_the_last_page_shared_with_a_waiting_follower(paged, shared_pages, tail):
    class SnapshotEngine(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            session = super().begin_prefill(sid, prompt_tokens, **options)
            session.snapshot_target_pages = frozenset()
            return session

    engine = SnapshotEngine(max_slots=2)
    if paged:
        engine.free_unpinned_page_count = 32
    with _manual_admission(engine) as sched:
        for last in (3, 4):
            tokens = [2] * (shared_pages * 1024) + [last] * tail
            sched.submit(tokens, max_tokens=1, temperature=0.0, top_p=1.0)
        sched._admit_pending()
        leader, = engine.sessions.values()
        assert leader.snapshot_target_pages == {shared_pages}


def test_failed_decoder_setup_finishes_only_its_row_and_releases_the_slot(monkeypatch):
    from torad_tpu.scheduler import loop

    class BatchEngine(_ScriptedEngine):
        def prefill_batched_chunks(self, sids, **options):
            return [self.prefill_one_chunk(sid) for sid in sids]

    engine = BatchEngine(max_slots=2)
    decoder = loop.IncrementalTokenizerDecoder

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(loop, "IncrementalTokenizerDecoder", decoder)
        raise ValueError("decoder unavailable")

    with _manual_admission(engine) as sched:
        monkeypatch.setattr(loop, "IncrementalTokenizerDecoder", fail_once)
        outputs = [sched.submit([i], max_tokens=1, temperature=0.0, top_p=1.0)[1] for i in (3, 4)]
        sched._admit_pending()
        sched._step_prefill_chunk(512)
        assert not engine.sessions
        failed, healthy = [list(iter(lambda q=q: q.get(timeout=2), None)) for q in outputs]
        assert failed[-1]["error"] == "decoder unavailable"
        assert healthy[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("coalesced", [False, True], ids=["single", "coalesced"])
def test_new_prefix_boundary_unblocks_follower_before_leader_finishes(coalesced):
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache

    class BoundaryEngine(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            sess = super().begin_prefill(sid, prompt_tokens, **options)
            sess.snapshot_target_pages = frozenset()
            hashes = self.prefix_cache.compute_page_hashes(prompt_tokens)
            boundary = self.prefix_cache.get_entry(hashes[1])
            if boundary and boundary.snapshot:
                sess.prefill_pos = boundary.snapshot.boundary_tokens
            return sess

        def prefill_one_chunk(self, sid, **options):
            sess = self.sessions[sid]
            hashes = self.prefix_cache.compute_page_hashes(sess.prefill_tokens)
            for i, h in enumerate(hashes):
                self.prefix_cache.insert_or_pin_page(hashes[i - 1] if i else None, h, sess.slot_id * 2 + i)
            self.prefix_cache.set_snapshot(hashes[1], BoundarySnapshot(boundary_tokens=2048))
            sess.last_snapshot_committed_page = 2
            sess.prefill_pos = 2048
            return 64, None

        def prefill_batched_chunks(self, sids, **options):
            return [self.prefill_one_chunk(sid) for sid in sids]

    engine = BoundaryEngine(max_slots=4)
    engine.prefix_cache = V3PagePrefixCache(page_size=1024)
    with _manual_admission(engine) as sched:
        for token in ([2, 7] if coalesced else [2]):
            sched.submit([token] * 2048 + [3], max_tokens=2, temperature=0.0, top_p=1.0)
        sched._admit_pending()
        for slot, session in enumerate(engine.sessions.values()):
            session.slot_id = slot
            session.prefill_pos = 1984
        sched.submit([2] * 2048 + [4], max_tokens=2, temperature=0.0, top_p=1.0)
        sched._admit_pending()
        assert sched.status().pending == 1
        sched._step_prefill_chunk(64)
        sched._admit_pending()
        follower, = [s for s in engine.sessions.values() if s.prefill_tokens[-1] == 4]
        assert follower.prefill_pos == 2048
        assert sched.status().prefilling == (3 if coalesced else 2)


@pytest.mark.parametrize("restored", [0, 1024, 2048])
def test_restore_bills_only_the_final_cache_match(restored):
    class Tiered(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            session = super().begin_prefill(sid, prompt_tokens, **options)
            session.prefill_pos = 2048
            session.pending_tier2_hashes = (b"first", b"second")
            return session

        def prefill_one_chunk(self, sid, **kwargs):
            session = self.sessions[sid]
            if session.pending_tier2_hashes:
                session.pending_tier2_hashes = ()
                session.prefill_pos = restored
            return super().prefill_one_chunk(sid, **kwargs)

    engine = Tiered()
    with _manual_admission(engine) as sched:
        rid, stream = sched.submit([2] * 2050, max_tokens=1, temperature=0, top_p=1, tenant_id="restore")
        sched._admit_pending()
        job, = sched._prefilling
        sched._step_prefill_chunk(4096)
        terminal = next(item for item in iter(lambda: stream.get(timeout=2), None) if item.get("done"))
        assert terminal["cached_tokens"] == restored
        acct = sched.pop_request_accounting(rid)
        assert acct["device_prefilled_tokens"] == 2050 - restored
        assert acct["resumed"] == bool(restored)
        assert sched._vtc.virtual_time(job.req.vtc_key) == 2050 - restored


@pytest.mark.parametrize("paged", [False, True])
def test_admission_charges_only_uncached_tokens_on_either_engine(paged):
    class PartiallyCachedEngine(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            session = super().begin_prefill(sid, prompt_tokens, **options)
            session.prefill_pos = 5
            return session

    engine = PartiallyCachedEngine()
    if paged:
        engine.free_unpinned_page_count = 32
    with _manual_admission(engine) as sched:
        sched.submit([2] * 12, max_tokens=1, temperature=0.0, top_p=1.0, tenant_id="tenant-b")
        sched._admit_pending()
        job, = sched._prefilling
        assert job.cached_tokens == 5
        assert sched._vtc.virtual_time(job.req.vtc_key) == 7


@pytest.mark.parametrize(("depth", "remaining", "speculative"), [(15, 8, False), (15, 16, True), (1, 2, True)])
def test_decode_respects_configured_verify_window(depth, remaining, speculative):
    from torad_tpu.scheduler.decode import pack_decode_step
    from torad_tpu.scheduler.requests import _ActiveDecode, _PendingRequest
    from torad_tpu.scheduler.stream import _AsyncOutQueue

    engine = _ScriptedEngine(max_context=64)
    engine.draft_depth = depth
    session = engine.begin_prefill("sid", [])
    session.token_ids = [1] * (64 - remaining)
    request = _PendingRequest(
        req_id="request", prompt_tokens=[1], max_tokens=32, temperature=0.0, top_p=1.0,
        stop_strings=(), out_queue=_AsyncOutQueue(), loop=None,
    )
    row = _ActiveDecode(req=request, session_id="sid", next_input_token=2, decoder=None, parser=None)
    _, draft, plain = pack_decode_step(engine, [row], True, pytest.fail, 64, [])
    assert draft.acts == ([row] if speculative else [])
    assert plain.acts == ([] if speculative else [row])


def test_read_only_session_map_counts_unallocated_pages_not_remaining_tokens():
    from types import MappingProxyType, SimpleNamespace

    from torad_tpu.scheduler.prefill import inflight_prefill_pages

    prompt = [1] * 3072
    session = SimpleNamespace(prefill_tokens=prompt, prefill_pos=0, page_table=[0, 1])
    engine = SimpleNamespace(sessions=MappingProxyType({"a": session}))
    job = SimpleNamespace(session_id="a", req=SimpleNamespace(prompt_tokens=prompt))
    assert inflight_prefill_pages(engine, [job]) == 1
