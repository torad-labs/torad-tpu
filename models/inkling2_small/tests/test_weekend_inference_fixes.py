"""Regression tests for the 5 weekend `torad-tpu-serve` inference fixes."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from fastapi.testclient import TestClient
import pytest

from models.inkling2_small.serving import agent_loop_circuit_breaker as breaker
from models.inkling2_small.serving import http_app
from models.inkling2_small.serving.anthropic_count_tokens_endpoint import normalize_count_tokens_body
from models.inkling2_small.serving.anthropic_message_batches_bridge import _openai_body
from models.inkling2_small.serving.chat_format import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_JSON,
    END_MESSAGE,
    END_SAMPLING,
    MSG_MODEL,
    Inkling2StreamParser,
    render_inkling2_prompt,
)
from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
from models.inkling2_small.serving.turn_continuity import (
    _render_multimodal_messages_segment,
    render_inkling2_suffix_messages,
)
from models.inkling2_small.tests.test_http_app_stabilization_e2e import Scheduler, make_app


# ---------------------------------------------------------------------------
# 1. Native `none..max` (`0.0..0.99`) effort preservation + `output_config.effort`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "body_extra,expected_effort,expected_level_str",
    [
        (
            {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "max"}},
            "max",
            "0.99",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}},
            "xhigh",
            "0.99",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "ultracode"}},
            "max",
            "0.99",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
            "high",
            "0.9",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}},
            "medium",
            "0.7",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
            "low",
            "0.2",
        ),
        (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "minimal"}},
            "minimal",
            "0.1",
        ),
        (
            {"thinking": {"type": "disabled"}},
            "none",
            "0",
        ),
    ],
)
def test_anthropic_output_config_effort_preserves_full_none_to_max_ladder(
    body_extra: dict[str, Any], expected_effort: str, expected_level_str: str
):
    base = {
        "model": "Inkling-2-Small-abliterated-W4A8-TPU",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "Review this PR."}],
        **body_extra,
    }
    msgs, _, effort = http_app._anthropic_to_openai_messages(base)
    assert effort == expected_effort
    _, _, ct_effort = normalize_count_tokens_body(base)
    assert ct_effort == expected_effort
    batch_body = _openai_body(base)
    assert batch_body["reasoning_effort"] == expected_effort

    rendered = render_inkling2_prompt(msgs, reasoning_effort=effort)
    assert f"<|message_system|><|content_text|>Thinking effort level: {expected_level_str}<|end_message|>" in rendered


def test_per_message_output_config_effort_overrides_request_default():
    body = {
        "model": "Inkling-2-Small-abliterated-W4A8-TPU",
        "max_tokens": 1024,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "medium"},
        "messages": [
            {"role": "user", "content": "Turn 1", "output_config": {"effort": "low"}},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Turn 2 hard problem", "output_config": {"effort": "max"}},
        ],
    }
    _, _, effort = http_app._anthropic_to_openai_messages(body)
    assert effort == "max"
    _, _, ct_effort = normalize_count_tokens_body(body)
    assert ct_effort == "max"


# ---------------------------------------------------------------------------
# 2. `Inkling2StreamParser` string-aware tag scanning & control-char escaping
# ---------------------------------------------------------------------------
def test_stream_parser_ignores_literal_end_message_inside_tool_json_string():
    parser = Inkling2StreamParser()
    cmd = "rg '<|end_message|>|<|content_invoke_tool_json|>' models/inkling2_small/serving/chat_format.py"
    raw = (
        f"{MSG_MODEL}Bash{CONTENT_TOOL_JSON}"
        + json.dumps({"name": "Bash", "args": {"command": cmd, "description": "Search markers"}})
        + f"{END_MESSAGE}{END_SAMPLING}"
    )
    streamed_args: list[str] = []
    # Feed byte-by-byte to stress partial control-tag holdback and incremental streaming
    for ch in raw:
        d = parser.feed(ch)
        for tcd in d.tool_call_deltas:
            fn = tcd.get("function") or {}
            if fn.get("arguments"):
                streamed_args.append(fn["arguments"])
    assert parser.stopped
    assert not parser.had_invalid_tool_json
    assert len(parser.all_tool_calls) == 1
    parsed_final = json.loads(parser.all_tool_calls[0]["function"]["arguments"])
    assert parsed_final["command"] == cmd
    parsed_stream = json.loads("".join(streamed_args))
    assert parsed_stream["command"] == cmd


def test_stream_parser_recovers_missing_end_message_between_parallel_tool_calls_without_leaking_tag():
    parser = Inkling2StreamParser()
    # Model omitted `<|end_message|>` after the first Bash JSON object before starting Read:
    raw = (
        f'{MSG_MODEL}Bash{CONTENT_TOOL_JSON}{{"name":"Bash","args":{{"command":"git status"}}}}'
        f'{MSG_MODEL}Read{CONTENT_TOOL_JSON}{{"name":"Read","args":{{"file_path":"a.py"}}}}{END_MESSAGE}'
        f"{END_SAMPLING}"
    )
    for idx in range(0, len(raw), 5):
        parser.feed(raw[idx : idx + 5])
    assert not parser.had_invalid_tool_json
    assert len(parser.all_tool_calls) == 2
    assert parser.all_tool_calls[0]["function"]["name"] == "Bash"
    assert json.loads(parser.all_tool_calls[0]["function"]["arguments"]) == {"command": "git status"}
    assert CONTENT_TOOL_JSON not in parser.all_tool_calls[0]["function"]["arguments"]
    assert parser.all_tool_calls[1]["function"]["name"] == "Read"
    assert json.loads(parser.all_tool_calls[1]["function"]["arguments"]) == {"file_path": "a.py"}


def test_stream_parser_escapes_raw_newlines_and_tabs_in_streamed_and_final_tool_json():
    parser = Inkling2StreamParser()
    # Raw unescaped newline and tab inside `"command"` string literal:
    raw = (
        f"{MSG_MODEL}Bash{CONTENT_TOOL_JSON}"
        '{"name":"Bash","args":{"command":"echo one\n\techo two"}}'
        f"{END_MESSAGE}{END_SAMPLING}"
    )
    streamed_pieces: list[str] = []
    for idx in range(0, len(raw), 3):
        d = parser.feed(raw[idx : idx + 3])
        for tcd in d.tool_call_deltas:
            piece = (tcd.get("function") or {}).get("arguments", "")
            if piece:
                streamed_pieces.append(piece)
    assert not parser.had_invalid_tool_json
    assert len(parser.all_tool_calls) == 1
    assert json.loads("".join(streamed_pieces)) == {"command": "echo one\n\techo two"}
    assert json.loads(parser.all_tool_calls[0]["function"]["arguments"]) == {
        "command": "echo one\n\techo two"
    }


# ---------------------------------------------------------------------------
# 3. Exact tool-argument key-order preservation across full, suffix & multimodal
# ---------------------------------------------------------------------------
def test_assistant_tool_call_args_preserve_emitted_order_for_kv_continuity():
    msgs = [
        {"role": "user", "content": "Edit file"},
        {
            "role": "assistant",
            "reasoning_content": "Checking lines",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps(
                            {"old_string": "a", "file_path": "foo.py", "new_string": "b"}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "user", "content": "Next"},
    ]
    full = render_inkling2_prompt(msgs, reasoning_effort="max")
    expected_call = (
        '<|message_model|>Edit<|content_invoke_tool_json|>{"name":"Edit","args":'
        '{"old_string":"a","file_path":"foo.py","new_string":"b"}}<|end_message|>'
    )
    assert expected_call in full
    prefix_1 = render_inkling2_prompt(msgs[:1], reasoning_effort="max")
    suffix_1 = render_inkling2_suffix_messages(msgs, 1, reasoning_effort="max")
    assert prefix_1 + suffix_1 == full

    mm_bytes, _ = _render_multimodal_messages_segment(
        msgs, 1, reasoning_effort="max", encode_text_fn=lambda s: list(s.encode("utf-8"))
    )
    assert bytes(mm_bytes).decode("utf-8") == suffix_1


# ---------------------------------------------------------------------------
# 4. `AgentToolLoopBreakerV3`: `<system-reminder>` resilience, `Bash("true")` & `/v1/messages`
# ---------------------------------------------------------------------------
def test_loop_breaker_ignores_system_reminder_blocks_and_flags_bash_true_on_repeat_2():
    loop = breaker.AgentToolLoopBreakerV3()
    # Two consecutive Bash("true") turns where Claude Code injected `<system-reminder>` alongside tool_result:
    messages = [
        {"role": "user", "content": "Start monitor and wait"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Wait for monitor events"},
                {"type": "tool_use", "id": "u1", "name": "Bash", "input": {"command": "true"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "u1", "content": ""},
                {"type": "text", "text": "<system-reminder>\nMonitor active.\n</system-reminder>"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Wait again"},
                {"type": "tool_use", "id": "u2", "name": "Bash", "input": {"command": "true"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "u2", "content": ""},
                {"type": "text", "text": "<system-reminder>\nStill active.\n</system-reminder>"},
            ],
        },
    ]
    verdict = loop.evaluate_messages(messages)
    assert verdict.action == "inject_loop_warning"
    assert verdict.reason == "noop_wait_poll_loop"
    assert "zero tool calls" in verdict.warning_nudge

    # Also verify `/v1/messages` (`_anthropic_to_openai_messages` splits `<system-reminder>` into user text msg)
    oa_msgs, _, _ = http_app._anthropic_to_openai_messages({"messages": messages})
    verdict_oa = loop.evaluate_messages(oa_msgs)
    assert verdict_oa.action == "inject_loop_warning"
    assert verdict_oa.reason == "noop_wait_poll_loop"


def test_v1_messages_endpoint_wires_loop_breaker_nudge():
    sched = Scheduler([{"content": "Ending turn cleanly."}, {"done": True, "finish_reason": "stop", "prompt_tokens": 32, "completion_tokens": 4}])
    app = make_app(sched)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Wait for events"}]
    for idx in range(2):
        tid = f"toolu_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": "true"}}],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tid, "content": ""},
                    {"type": "text", "text": "<system-reminder>hook ok</system-reminder>"},
                ],
            }
        )
    with TestClient(app) as client:
        resp = client.post("/v1/messages", json={"model": "fixture", "max_tokens": 64, "messages": messages})
    assert resp.status_code == 200
    assert app.state.tool_loop_breaker.stats()["warnings_injected"] == 1


# ---------------------------------------------------------------------------
# 5. `AsyncLiveTPUv3Scheduler`: Thinking repetition-loop & cliff rescue
# ---------------------------------------------------------------------------
class _SpecialVocabTokenizer:
    VOCAB = {
        CONTENT_THINKING: 10,
        END_MESSAGE: 11,
        MSG_MODEL: 12,
        CONTENT_TEXT: 13,
        END_SAMPLING: 14,
        "alpha ": 20,
        "beta ": 21,
        "gamma ": 22,
        "delta ": 23,
        "epsilon ": 24,
        "zeta ": 25,
        "eta ": 26,
        "theta ": 27,
        "Final verdict: LGTM.": 30,
    }
    ID_TO_STR = {v: k for k, v in VOCAB.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self.VOCAB)

    def token_to_id(self, tok: str) -> int | None:
        return self.VOCAB.get(tok)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(self.ID_TO_STR.get(int(i), "") for i in ids)


@dataclass
class _MockSession:
    token_ids: list[int] = field(default_factory=list)
    page_table: list[int] = field(default_factory=lambda: [1, 2, 3, 4])


class _LoopThenAnswerEngine:
    devices: list[Any] = []
    max_slots = 4
    max_context = 8192
    global_kv_pages = 1280
    free_page_count = 1280
    dspark_weights = object()
    supports_stochastic_dspark = True
    draft_depth = 7
    num_chips = 4
    prefix_cache = None
    stop_token_ids = (14,)

    def __init__(self, *, non_repeating_unique_thinking: bool = False) -> None:
        self.sessions: dict[str, _MockSession] = {}
        self.plain_anchors_seen: list[int] = []
        self._non_repeating = non_repeating_unique_thinking
        self._counter = 100

    def begin_prefill(self, session_id: str, prompt_tokens: list[int], **kwargs: Any) -> Any:
        _ = kwargs
        from types import SimpleNamespace

        self.sessions[session_id] = _MockSession(token_ids=list(prompt_tokens))
        return SimpleNamespace(slot_id=0, prefill_pos=0, prefill_tokens=list(prompt_tokens))

    def prefill_one_chunk(self, sid: str, max_chunk_tokens: int | None = None, **kwargs: Any) -> tuple[bool, int]:
        _ = (max_chunk_tokens, kwargs)
        # Open `<|content_thinking|>` as first generated token:
        return True, 10

    def decode_step_dspark(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
    ) -> list[list[int]]:
        _ = (temperatures, top_ps)
        out: list[list[int]] = []
        for sid, anc in zip(session_ids, input_tokens):
            s = self.sessions[sid]
            if anc == 12:
                # After `<|end_message|>` -> `<|message_model|>`, emit `<|content_text|>Final verdict: LGTM.<|end_message|><|content_model_end_sampling|>`
                seq = [13, 30, 11, 14]
            elif self._non_repeating:
                seq = [self._counter + k for k in range(8)]
                self._counter += 8
            else:
                # Endless 8-token repetition loop inside `<|content_thinking|>`:
                seq = [20, 21, 22, 23, 24, 25, 26, 27]
            s.token_ids.append(int(anc))
            s.token_ids.extend(seq[:-1])
            out.append(seq)
        return out

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
    ) -> list[int]:
        _ = (temperatures, top_ps)
        out: list[int] = []
        for sid, anc in zip(session_ids, input_tokens):
            self.plain_anchors_seen.append(int(anc))
            self.sessions[sid].token_ids.append(int(anc))
            # Given `<|end_message|>` (11), target emits `<|message_model|>` (12):
            out.append(12 if int(anc) == 11 else 20)
        return out

    def close_session(self, sid: str, commit_turn: bool = False) -> None:
        _ = commit_turn
        self.sessions.pop(sid, None)


def test_scheduler_breaks_thinking_repetition_loop_and_emits_verdict():
    eng = _LoopThenAnswerEngine()
    tok = _SpecialVocabTokenizer()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=4)
    try:
        _, q = sched.submit([1, 2, 3], max_tokens=512, temperature=1.0, top_p=1.0, stop_strings=())
        reasoning_chunks: list[str] = []
        content_chunks: list[str] = []
        done_item: dict[str, Any] | None = None
        while True:
            item = q.get(timeout=5.0)
            if item is None:
                break
            if item.get("done"):
                done_item = item
                continue
            if item.get("reasoning"):
                reasoning_chunks.append(item["reasoning"])
            if item.get("content"):
                content_chunks.append(item["content"])
        assert done_item is not None
        assert done_item["finish_reason"] == "stop"
        assert done_item["completion_tokens"] < 200
        assert 11 in eng.plain_anchors_seen, "Expected `<|end_message|>` (11) routed through plain anchor refresh"
        assert sched.metrics_snapshot()["forced_thinking_closes"]["loop"] == 1
        assert "".join(content_chunks) == "Final verdict: LGTM."
        assert "alpha beta " in "".join(reasoning_chunks)
    finally:
        sched.stop()


def test_scheduler_thinking_cliff_rescue_prevents_32k_style_blowout():
    # Non-repeating thinking that never closes on its own: with max_tokens=2048, cliff reserve=256
    # lets thinking run freely to ~1792 tokens, then closes `<|end_message|>` so the verdict emits!
    eng = _LoopThenAnswerEngine(non_repeating_unique_thinking=True)
    tok = _SpecialVocabTokenizer()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=4)
    try:
        _, q = sched.submit([1, 2, 3], max_tokens=2048, temperature=1.0, top_p=1.0, stop_strings=())
        content_chunks: list[str] = []
        done_item: dict[str, Any] | None = None
        while True:
            item = q.get(timeout=5.0)
            if item is None:
                break
            if item.get("done"):
                done_item = item
                continue
            if item.get("content"):
                content_chunks.append(item["content"])
        assert done_item is not None
        assert done_item["finish_reason"] == "stop"
        assert 1780 <= done_item["completion_tokens"] < 2048
        assert 11 in eng.plain_anchors_seen
        assert sched.metrics_snapshot()["forced_thinking_closes"]["cliff"] == 1
        assert "".join(content_chunks) == "Final verdict: LGTM."
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# 6. Astra 6.2 Cross-Review Regression Coverage (#1, #3, #4, #5)
# ---------------------------------------------------------------------------
def test_build_binary_inventory_covers_every_runtime_module():
    from pathlib import Path
    from scripts.build_binary import _collect_module_targets

    repo_root = Path(__file__).resolve().parents[3]
    listed = {
        t.source_path.relative_to(repo_root).as_posix()
        for t in _collect_module_targets(repo_root)
        if t.source_path is not None
    }
    all_runtime_py = {
        p.relative_to(repo_root).as_posix()
        for p in (repo_root / "models" / "inkling2_small").rglob("*.py")
        if "/tests/" not in p.as_posix()
    }
    assert all_runtime_py - listed == set()


def test_numeric_effort_and_historical_per_message_scope_across_all_endpoints():
    # Numeric 0 / 0.0 / 0.5 / 0.99 must never silently map to 0.9 or get dropped by `or`:
    for num_val, want_num, want_tag in ((0, 0.0, "0"), (0.0, 0.0, "0"), (0.5, 0.5, "0.5"), (0.99, 0.99, "0.99")):
        body = {"messages": [{"role": "user", "content": "hi"}], "output_config": {"effort": num_val}}
        _, _, eff_m = http_app._anthropic_to_openai_messages(body)
        assert eff_m == want_num
        assert f"Thinking effort level: {want_tag}<|end_message|>" in render_inkling2_prompt(
            body["messages"], reasoning_effort=eff_m
        )
        assert normalize_count_tokens_body({"model": "m", **body})[2] == want_num
        assert _openai_body({"model": "m", "max_tokens": 64, **body})["reasoning_effort"] == want_num

    # Chat completions `reasoning_effort: 0` must not fall through `or` to `0.9`:
    sched = Scheduler([{"content": "ok"}, {"done": True, "finish_reason": "stop", "prompt_tokens": 8, "completion_tokens": 1}])
    app = make_app(sched)
    with TestClient(app) as client:
        r0 = client.post(
            "/v1/chat/completions",
            json={"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 0},
        )
    assert r0.status_code == 200
    assert "Thinking effort level: 0<|end_message|>" in "".join(chr(c) for c in sched.submissions[-1][0])

    # Historical Turn-1 `output_config.effort = "low"` MUST NOT override Turn-2 top-level `"max"`:
    multi_turn = {
        "model": "m",
        "max_tokens": 64,
        "output_config": {"effort": "max"},
        "messages": [
            {"role": "user", "content": "turn 1", "output_config": {"effort": "low"}},
            {"role": "assistant", "content": "reply 1"},
            {"role": "user", "content": "turn 2"},
        ],
    }
    assert http_app._anthropic_to_openai_messages(multi_turn)[2] == "max"
    assert normalize_count_tokens_body(multi_turn)[2] == "max"
    assert _openai_body(multi_turn)["reasoning_effort"] == "max"


def test_stream_parser_recovers_from_unbalanced_quote_and_preserves_literal_endoftext():
    from models.inkling2_small.serving.chat_format import ENDOFTEXT

    # 1. Malformed tool 1 with an unbalanced `"` must still close at `<|end_message|><|message_model|>`
    #    so parallel tool 2 and trailing text are NOT swallowed:
    p1 = Inkling2StreamParser()
    malformed_then_valid = (
        f'{MSG_MODEL}Bash{CONTENT_TOOL_JSON}{{"name":"Bash","args":{{"command":"echo \\"unclosed}}}}'
        f"{END_MESSAGE}"
        f'{MSG_MODEL}Read{CONTENT_TOOL_JSON}{{"name":"Read","args":{{"file_path":"a.py"}}}}'
        f"{END_MESSAGE}"
        f"{MSG_MODEL}{CONTENT_TEXT}Done.{END_MESSAGE}{END_SAMPLING}"
    )
    for idx in range(0, len(malformed_then_valid), 5):
        p1.feed(malformed_then_valid[idx : idx + 5])
    p1.flush()
    assert len(p1.all_tool_calls) == 2
    assert p1.all_tool_calls[1]["function"]["name"] == "Read"
    assert json.loads(p1.all_tool_calls[1]["function"]["arguments"]) == {"file_path": "a.py"}
    assert "".join(p1.full_content) == "Done."

    # 2. Literal `<|endoftext|>` inside a valid Edit JSON string must NOT truncate the tool call:
    p2 = Inkling2StreamParser()
    raw_edit = (
        f'{MSG_MODEL}Edit{CONTENT_TOOL_JSON}'
        f'{{"name":"Edit","args":{{"old_string":"STOP = \\"{ENDOFTEXT}\\"","new_string":"x"}}}}'
        f"{END_MESSAGE}{END_SAMPLING}"
    )
    p2.feed(raw_edit)
    p2.flush()
    assert not p2.had_invalid_tool_json
    assert len(p2.all_tool_calls) == 1
    assert json.loads(p2.all_tool_calls[0]["function"]["arguments"]) == {
        "old_string": f'STOP = "{ENDOFTEXT}"',
        "new_string": "x",
    }


def test_host_kv_pool_uses_single_flat_buffer_per_page_for_linux_vma_safety():
    import numpy as np
    import ml_dtypes
    from models.inkling2_small.serving.tiered_kv_manager import HostPinnedKVPoolV3, KVPage

    pool = HostPinnedKVPoolV3(
        num_chips=4,
        page_size=16,
        num_layers=2,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype="int8",
        v_dtype="int4",
        include_v_means_rot=True,
        include_dspark_global=True,
        max_host_pages=8,
    )
    assert pool.pinned_host is False
    page = KVPage(
        k=np.ones((4, 2, 2, 16, 128), dtype=np.int8),
        v=np.full((4, 2, 2, 16, 64), 0x37, dtype=np.uint8),
        k_scales=np.ones((4, 2, 2, 16), dtype=ml_dtypes.bfloat16),
        v_scales=np.ones((4, 2, 2, 16), dtype=ml_dtypes.bfloat16),
        v_means_rot=np.ones((4, 2, 2, 128), dtype=ml_dtypes.bfloat16),
        dspark_k=np.ones((4, 1, 2, 16, 128), dtype=np.int8),
        dspark_v=np.ones((4, 1, 2, 16, 128), dtype=np.int8),
        dspark_k_scales=np.ones((4, 1, 2, 16), dtype=ml_dtypes.bfloat16),
        dspark_v_scales=np.ones((4, 1, 2, 16), dtype=ml_dtypes.bfloat16),
        kv_mode="k8v4_for",
        fwht_rotated=True,
    )
    slot = pool.alloc_slot()
    pool.write_page(slot, page)
    read_back = pool.read_page(slot)

    # All 9 arrays in `read_back` MUST share ONE single `owndata=True` backing buffer (1 VMA/page, not 9..36!):
    owners = set()
    for fname in ("k", "v", "k_scales", "v_scales", "v_means_rot", "dspark_k", "dspark_v", "dspark_k_scales", "dspark_v_scales"):
        arr = getattr(read_back, fname)
        assert arr is not None
        np.testing.assert_array_equal(arr, getattr(page, fname))
        base = arr
        while isinstance(base.base, np.ndarray):
            base = base.base
        assert base.flags.owndata
        owners.add(id(base))
    assert len(owners) == 1
    pool.free_slot(slot)
    assert pool.bytes_used == 0
