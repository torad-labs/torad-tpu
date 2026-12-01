"""Tests for TurnTranscriptTokenCache and AsyncTurnParker (`turn_continuity.py`)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import time
from typing import Any

from models.inkling2_small.serving.chat_format import (
    END_MESSAGE,
    END_SAMPLING,
    Inkling2StreamParser,
    render_inkling2_prompt,
)
from models.inkling2_small.serving.turn_continuity import (
    AsyncTurnParker,
    PendingTurnParkJob,
    TurnTranscriptTokenCache,
    canonical_message_digest,
    render_inkling2_suffix_messages,
)


@dataclass
class _EncodedIds:
    ids: list[int]


class _SpecialAwareToyTokenizer:
    """Deterministic special-token-aware byte tokenizer that mirrors HuggingFace `tokenizers`
    splitting on `<|...|>` control tags (`encode(A + B) == encode(A) + encode(B)` across tags)."""

    SPECIALS = (
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    )

    def __init__(self) -> None:
        self._spec_to_id = {s: 200_000 + i for i, s in enumerate(self.SPECIALS)}
        self.encode_calls: int = 0
        self.encoded_chars_total: int = 0

    @property
    def end_sampling_id(self) -> int:
        return self._spec_to_id[END_SAMPLING]

    def encode(self, text: str, add_special_tokens: bool = False) -> _EncodedIds:
        del add_special_tokens
        self.encode_calls += 1
        self.encoded_chars_total += len(text)
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched_spec = None
            if text[i : i + 2] == "<|":
                for sp, sid in self._spec_to_id.items():
                    if text.startswith(sp, i):
                        matched_spec = (sp, sid)
                        break
            if matched_spec is not None:
                out.append(matched_spec[1])
                i += len(matched_spec[0])
            else:
                out.append(ord(text[i]) + 10)
                i += 1
        return _EncodedIds(ids=out)


def test_canonical_digest_ignores_json_key_order_and_whitespace_and_empty_content():
    msg_from_model = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Let me inspect lines 1 to 50.",
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path":"/repo/engine.py","start_line":1,"end_line":50}',
                },
            }
        ],
    }
    msg_from_client_roundtrip = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Let me inspect lines 1 to 50.",
        "tool_calls": [
            {
                "id": "toolu_different_id_from_proxy",
                "type": "function",
                "function": {
                    "name": "read_file",
                    # Client re-serialized keys in alphabetical order with spaces!
                    "arguments": '{ "end_line": 50, "path": "/repo/engine.py", "start_line": 1 }',
                },
            }
        ],
    }
    assert canonical_message_digest(msg_from_model) == canonical_message_digest(msg_from_client_roundtrip)


def test_turn_transcript_token_cache_preserves_exact_non_alphabetical_tool_tokens():
    """Even when Turn 1 generates tool args in non-alphabetical key order (`path`, `start_line`, `end_line`)
    and Turn 2's client sends sorted JSON (`end_line`, `path`, `start_line`), `encode_with_continuity`
    splices the EXACT Turn 1 generated token IDs so `TurnAwarePrefixCacheV3` gets a 100% hit!"""
    tok = _SpecialAwareToyTokenizer()
    cache = TurnTranscriptTokenCache()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {"type": "object"},
            },
        }
    ]
    turn1_msgs = [
        {"role": "system", "content": "You are Inkling."},
        {"role": "user", "content": "Read engine.py lines 1-50."},
    ]
    prompt1_ids = cache.encode_with_continuity(
        tok, turn1_msgs, tools=tools, reasoning_effort="xhigh"
    )

    # Model generates non-alphabetical tool args (`path`, `start_line`, `end_line`)
    raw_model_gen = (
        "<|message_model|><|content_thinking|>Reading file.<|end_message|>"
        '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"engine.py","start_line":1,"end_line":50}}<|end_message|>'
    )
    gen_before_eos = tok.encode(raw_model_gen).ids

    parser = Inkling2StreamParser()
    parser.feed(raw_model_gen + END_SAMPLING)
    assistant_msg = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "".join(parser.full_reasoning),
        "tool_calls": parser.all_tool_calls,
    }
    cache.record_completed_turn(
        turn1_msgs,
        assistant_msg,
        prompt1_ids,
        gen_before_eos,
        tok.end_sampling_id,
        tools=tools,
        reasoning_effort="xhigh",
    )

    # Client sends Turn 2 with re-sorted JSON keys + spaces + tool result
    reordered_assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Reading file.",
        "tool_calls": [
            {
                "id": "call_xyz",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps(
                        {"end_line": 50, "path": "engine.py", "start_line": 1}, indent=2
                    ),
                },
            }
        ],
    }
    turn2_msgs = turn1_msgs + [
        reordered_assistant,
        {"role": "tool", "tool_call_id": "call_xyz", "content": "1: import jax\n"},
    ]

    chars_before = tok.encoded_chars_total
    prompt2_ids = cache.encode_with_continuity(
        tok, turn2_msgs, tools=tools, reasoning_effort="xhigh"
    )
    chars_encoded_on_turn2 = tok.encoded_chars_total - chars_before

    expected_parked_prefix = prompt1_ids + gen_before_eos + [tok.end_sampling_id]
    assert prompt2_ids[: len(expected_parked_prefix)] == expected_parked_prefix
    # Only the short tool_result suffix was BPE-encoded on Turn 2!
    assert chars_encoded_on_turn2 < 80
    assert cache.hits >= 1


def test_suffix_renderer_matches_full_render_across_tool_and_user_turns():
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Run ls"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Thinking...",
            "tool_calls": [
                {
                    "id": "tc_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc_1", "content": "README.md\n"},
        {"role": "user", "content": "Thanks!"},
    ]
    full = render_inkling2_prompt(msgs, tools=tools, reasoning_effort="high")
    prefix = render_inkling2_prompt(msgs[:3], tools=tools, reasoning_effort="high")
    suffix = render_inkling2_suffix_messages(msgs, 3, reasoning_effort="high")
    assert prefix + suffix == full


def test_async_turn_parker_non_blocking_submit_and_reclaim():
    unblock_ev = threading.Event()
    started_ev = threading.Event()
    copied_calls: list[int] = []

    class _FakeDeviceArray:
        def __init__(self, val: int) -> None:
            self.val = val

        def copy_to_host_async(self) -> None:
            copied_calls.append(self.val)

    def _slow_commit(job: PendingTurnParkJob) -> tuple[int, list[int]]:
        started_ev.set()
        unblock_ev.wait(timeout=2.0)
        # Keep page 10 cached, reclaim private tail page 11
        return job.slot_id, [11]

    parker = AsyncTurnParker(_slow_commit)
    try:
        t0 = time.perf_counter()
        parker.submit(
            PendingTurnParkJob(
                session_id="s1",
                slot_id=3,
                token_ids=[1, 2, 3],
                page_table=[10, 11],
                cached_page_hashes=[],
                device_boundary_tuple=(_FakeDeviceArray(1), _FakeDeviceArray(2)),
                device_tail_tuple=(_FakeDeviceArray(3),),
                tail_phys_page=11,
                submitted_at=t0,
            )
        )
        submit_ms = (time.perf_counter() - t0) * 1000.0
        # Submit never waits on _slow_commit!
        assert submit_ms < 20.0
        assert copied_calls == [1, 2, 3]
        assert started_ev.wait(timeout=1.0)
        assert parker.pending_count == 1
        assert parker.drain_reclaimed() == ([], [])

        unblock_ev.set()
        assert parker.flush(timeout=2.0)
        assert parker.pending_count == 0
        slots, pages = parker.drain_reclaimed()
        assert slots == [3]
        assert pages == [11]
    finally:
        unblock_ev.set()
        parker.close()


def test_async_turn_parker_recovers_slot_and_uncached_pages_on_commit_error():
    def _failing_commit(_job: PendingTurnParkJob) -> tuple[int, list[int]]:
        raise RuntimeError("simulated D2H error")

    parker = AsyncTurnParker(_failing_commit)
    try:
        parker.submit(
            PendingTurnParkJob(
                session_id="s_err",
                slot_id=7,
                token_ids=[1, 2],
                page_table=[20, 21, 22],
                cached_page_hashes=[b"h0"],
                device_boundary_tuple=(),
                device_tail_tuple=None,
                tail_phys_page=22,
                submitted_at=time.perf_counter(),
            )
        )
        assert parker.flush(timeout=2.0)
        slots, pages = parker.drain_reclaimed()
        assert slots == [7]
        # Page 20 was already in prefix_cache (`cached_page_hashes=[b"h0"]`), 21 & 22 were private!
        assert pages == [21, 22]
        assert parker.stats()["errors"] == 1
    finally:
        parker.close()


def test_anthropic_messages_sse_streams_tool_call_deltas_live_and_records_turn_tokens():
    """Verify `/v1/messages` SSE streams `input_json_delta` chunks incrementally BEFORE `<|end_message|>`
    (fixing the 15-25s silent pause on large tool calls) and splices exact Turn 1 tokens on Turn 2."""
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app
    from models.inkling2_small.serving.scheduler import _AsyncOutQueue

    tok = _SpecialAwareToyTokenizer()
    vocab = {sp: sid for sp, sid in tok._spec_to_id.items()}
    tok.get_vocab = lambda: vocab  # type: ignore[attr-defined]

    submitted_prompts: list[list[int]] = []
    raw_turn1_gen = (
        "<|message_model|><|content_thinking|>Plan edit.<|end_message|>"
        '<|message_model|>write_file<|content_invoke_tool_json|>{"name":"write_file","args":{"path":"a.py","content":"x=1"}}<|end_message|>'
    )
    gen_before_eos = tuple(tok.encode(raw_turn1_gen).ids)

    class _FakeEngine:
        num_chips = 4
        devices = []
        supports_stochastic_dspark = True
        total_prefill_tokens = 0
        total_decode_tokens = 0
        dspark_steps = 0
        dspark_accepted_total = 0

    class _FakeScheduler:
        engine = _FakeEngine()
        use_dspark = True
        _active: list[Any] = []
        _prefilling: list[Any] = []
        _pending: list[Any] = []

        class _Thread:
            @staticmethod
            def is_alive() -> bool:
                return True

        _thread = _Thread()

        def submit(self, prompt_tokens: list[int], **kwargs: Any):
            submitted_prompts.append(list(prompt_tokens))
            q = _AsyncOutQueue(loop=kwargs.get("loop"))
            # Push incremental `tool_call_deltas` BEFORE `tool_calls` (`<|end_message|>`)!
            q.put(
                {
                    "reasoning": "Plan edit.",
                    "content": "",
                    "tool_calls": [],
                    "tool_call_deltas": [
                        {
                            "index": 0,
                            "id": "call_live_1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": ""},
                        },
                        {
                            "index": 0,
                            "function": {"arguments": '{"path":"a.py",'},
                        },
                    ],
                }
            )
            q.put(
                {
                    "reasoning": "",
                    "content": "",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_live_1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": '{"path":"a.py","content":"x=1"}',
                            },
                        }
                    ],
                    "tool_call_deltas": [
                        {
                            "index": 0,
                            "function": {"arguments": '"content":"x=1"}'},
                        }
                    ],
                }
            )
            q.put(
                {
                    "done": True,
                    "finish_reason": "tool_calls",
                    "prompt_tokens": len(prompt_tokens),
                    "cached_tokens": 0,
                    "completion_tokens": len(gen_before_eos) + 1,
                    "generated_tokens_before_eos": gen_before_eos,
                    "stopped_token_id": tok.end_sampling_id,
                }
            )
            q.put(None)
            return f"req-{len(submitted_prompts)}", q

    app = build_v3_app(
        _FakeScheduler(),  # type: ignore[arg-type]
        tok,
        model_id="Inkling-2-Small",
        max_context=32768,
    )
    client = TestClient(app)

    tools_anth = [
        {"name": "write_file", "description": "Write file", "input_schema": {"type": "object"}}
    ]
    r1 = client.post(
        "/v1/messages",
        json={
            "model": "Inkling-2-Small",
            "max_tokens": 256,
            "stream": True,
            "tools": tools_anth,
            "thinking": {"type": "enabled", "effort": "xhigh"},
            "messages": [{"role": "user", "content": "Create a.py"}],
        },
    )
    assert r1.status_code == 200
    body_txt = r1.text
    # Incremental input_json_delta pieces were streamed individually (2 deltas, 1 start, 1 stop)!
    assert body_txt.count('"type": "input_json_delta"') == 2
    assert '"partial_json": "{\\"path\\":\\"a.py\\","' in body_txt
    assert '"partial_json": "\\"content\\":\\"x=1\\"}"' in body_txt
    assert '"stop_reason": "tool_use"' in body_txt

    # Turn 2 sends re-ordered dict keys (`content` before `path`) — TurnTranscriptTokenCache splices exact Turn 1 tokens!
    r2 = client.post(
        "/v1/messages",
        json={
            "model": "Inkling-2-Small",
            "max_tokens": 256,
            "stream": False,
            "tools": tools_anth,
            "thinking": {"type": "enabled", "effort": "xhigh"},
            "messages": [
                {"role": "user", "content": "Create a.py"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Plan edit."},
                        {
                            "type": "tool_use",
                            "id": "call_live_1",
                            "name": "write_file",
                            "input": {"content": "x=1", "path": "a.py"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_live_1",
                            "content": "Created file.",
                        }
                    ],
                },
            ],
        },
    )
    assert r2.status_code == 200
    expected_prefix = submitted_prompts[0] + list(gen_before_eos) + [tok.end_sampling_id]
    assert submitted_prompts[1][: len(expected_prefix)] == expected_prefix
    m = client.get("/metrics").json()
    assert m["turn_token_cache"]["hits"] >= 1


def test_async_turn_parker_wait_if_matching_skips_unrelated_sessions():
    """Verify `wait_if_matching` returns immediately for unrelated prompts while awaiting matching ones."""
    import threading
    from models.inkling2_small.serving.turn_continuity import AsyncTurnParker, PendingTurnParkJob

    gate = threading.Event()
    started = threading.Event()

    def _slow_commit(job: PendingTurnParkJob):
        started.set()
        gate.wait(timeout=5.0)
        return job.slot_id, []

    parker = AsyncTurnParker(_slow_commit)
    try:
        sess_a_toks = list(range(10, 120))
        parker.submit(
            PendingTurnParkJob(
                session_id="sess-a",
                slot_id=0,
                token_ids=sess_a_toks,
                page_table=[0],
                cached_page_hashes=[],
                device_boundary_tuple=(),
                device_tail_tuple=None,
                tail_phys_page=None,
                submitted_at=0.0,
            )
        )
        assert started.wait(timeout=2.0)

        # Unrelated session B must NOT stall waiting on sess-a's D2H copy!
        sess_b_toks = list(range(500, 620))
        t0 = time.monotonic()
        waited_b = parker.wait_if_matching(sess_b_toks, timeout=2.0)
        dt_b = time.monotonic() - t0
        assert waited_b is False
        assert dt_b < 0.25

        # Follow-up turn of session A MUST wait until sess-a finishes committing
        done_a = threading.Event()
        waited_a_box: list[bool] = []

        def _waiter():
            waited_a_box.append(parker.wait_if_matching(sess_a_toks + [999, 1000], timeout=3.0))
            done_a.set()

        th = threading.Thread(target=_waiter, daemon=True)
        th.start()
        time.sleep(0.05)
        assert not done_a.is_set()
        gate.set()
        assert done_a.wait(timeout=2.0)
        assert waited_a_box == [True]
    finally:
        gate.set()
        parker.close(timeout=2.0)


def test_http_app_records_slo_telemetry_and_exposes_prometheus_endpoint():
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app
    from models.inkling2_small.serving.scheduler import _AsyncOutQueue

    tok = _SpecialAwareToyTokenizer()
    clock_t = [10.0]

    class _FakeEng:
        num_chips = 4
        devices = []
        supports_stochastic_dspark = True
        total_prefill_tokens = 12
        total_decode_tokens = 4
        dspark_steps = 1
        dspark_accepted_total = 3

    class _FakeSched:
        engine = _FakeEng()
        use_dspark = True
        _active: list[Any] = []
        _prefilling: list[Any] = []
        _pending: list[Any] = []

        class _Thread:
            @staticmethod
            def is_alive() -> bool:
                return True

        _thread = _Thread()

        def submit(self, prompt_tokens: list[int], **kwargs: Any):
            q = _AsyncOutQueue(loop=kwargs.get("loop"))
            clock_t[0] += 0.05
            q.put({"reasoning": "", "content": "ok", "tool_calls": []})
            clock_t[0] += 0.02
            q.put(
                {
                    "done": True,
                    "finish_reason": "stop",
                    "prompt_tokens": len(prompt_tokens),
                    "cached_tokens": max(0, len(prompt_tokens) - 2),
                    "completion_tokens": 3,
                }
            )
            q.put(None)
            return "slo1", q

    app = build_v3_app(
        _FakeSched(),  # type: ignore[arg-type]
        tok,
        model_id="test-inkling",
        max_context=32768,
        enable_preemption_watcher=False,
        clock_fn=lambda: clock_t[0],
    )
    client = TestClient(app)
    r1 = client.post(
        "/v1/chat/completions",
        headers={"x-tenant-id": "interactive"},
        json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/v1/messages",
        headers={"x-tenant-id": "background"},
        json={"messages": [{"role": "user", "content": "yo"}], "max_tokens": 16, "stream": True},
    )
    assert r2.status_code == 200

    m = client.get("/metrics").json()
    assert "slo" in m
    assert m["slo"]["sample_count"] == 2
    assert m["slo"]["goodput"]["total_requests"] == 2

    prom = client.get("/metrics/prometheus")
    assert prom.status_code == 200
    assert "text/plain" in prom.headers["content-type"]
    assert "ttft_ms" in prom.text



