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


def test_stream_parser_chunk_split_tags_literal_non_special_and_backslash_ctrl():
    from models.inkling2_small.serving.chat_format import (
        CONTENT_THINKING,
        ENDOFTEXT,
        _escape_raw_json_string_controls,
    )

    # 1. `is_special_token=False` MUST stay literal even when `self._buf` had leftover partial `<|`:
    p_lit = Inkling2StreamParser()
    p_lit.feed(f"{MSG_MODEL}{CONTENT_THINKING}", is_special_token=True)
    p_lit.feed("checking <|", is_special_token=None)  # leaves `<|` in `self._buf`
    p_lit.feed(f"{END_MESSAGE}{CONTENT_TEXT}NOT_A_LEAK", is_special_token=False)
    p_lit.feed(END_MESSAGE, is_special_token=True)
    p_lit.feed(CONTENT_TEXT, is_special_token=True)
    p_lit.feed("final answer", is_special_token=False)
    p_lit.flush()
    assert f"checking <|{END_MESSAGE}{CONTENT_TEXT}NOT_A_LEAK" == "".join(p_lit.full_reasoning)
    assert "".join(p_lit.full_content) == "final answer"

    # 2. Chunk split right after `<|endoftext|>` inside a tool JSON string MUST NOT stop early:
    p_eos = Inkling2StreamParser()
    p_eos.feed(f'{MSG_MODEL}Edit{CONTENT_TOOL_JSON}{{"name":"Edit","args":{{"s":"a {ENDOFTEXT}')
    assert not p_eos.stopped
    p_eos.feed(f' b"}}}}{END_MESSAGE}')
    assert not p_eos.stopped
    p_eos.feed(END_SAMPLING)
    assert p_eos.stopped
    assert len(p_eos.all_tool_calls) == 1
    assert json.loads(p_eos.all_tool_calls[0]["function"]["arguments"]) == {"s": f"a {ENDOFTEXT} b"}

    # 3. Same-chunk tool entry + trailing `<|end_message|>` inside unclosed quote recovers cleanly:
    p_same = Inkling2StreamParser()
    p_same.feed(f'{MSG_MODEL}Bash{CONTENT_TOOL_JSON}{{"name":"Bash","args":{{"cmd":"unclosed{END_MESSAGE}')
    p_same.feed(f'{MSG_MODEL}Read{CONTENT_TOOL_JSON}{{"name":"Read","args":{{"p":"x"}}}}{END_MESSAGE}{END_SAMPLING}')
    p_same.flush()
    assert len(p_same.all_tool_calls) == 2
    assert p_same.all_tool_calls[1]["function"]["name"] == "Read"
    assert json.loads(p_same.all_tool_calls[1]["function"]["arguments"]) == {"p": "x"}

    # 4. Same-chunk tool entry + trailing literal `<|end_message|>` inside valid JSON string preserves it:
    p_same_lit = Inkling2StreamParser()
    p_same_lit.feed(f'{MSG_MODEL}Edit{CONTENT_TOOL_JSON}{{"name":"Edit","args":{{"s":"{END_MESSAGE}')
    p_same_lit.feed(f' tail"}}}}{END_MESSAGE}{END_SAMPLING}')
    p_same_lit.flush()
    assert len(p_same_lit.all_tool_calls) == 1
    assert json.loads(p_same_lit.all_tool_calls[0]["function"]["arguments"]) == {"s": f"{END_MESSAGE} tail"}

    # 5. Raw `\<LF>` (e.g. bash line continuation) inside tool JSON string escapes to valid JSON losslessly:
    raw_json = '{"cmd":"echo a \\\nb"}'
    escaped = _escape_raw_json_string_controls(raw_json)
    assert json.loads(escaped) == {"cmd": "echo a \\\nb"}

    p_ctrl = Inkling2StreamParser()
    p_ctrl.feed(f'{MSG_MODEL}Bash{CONTENT_TOOL_JSON}{{"name":"Bash","args":{{"cmd":"echo a \\')
    p_ctrl.feed(f'\nb"}}}}{END_MESSAGE}{END_SAMPLING}')
    p_ctrl.flush()
    assert not p_ctrl.had_invalid_tool_json
    assert len(p_ctrl.all_tool_calls) == 1
    assert json.loads(p_ctrl.all_tool_calls[0]["function"]["arguments"]) == {"cmd": "echo a \\\nb"}

    # 6. Plain untagged text followed by stop marker in ONE chunk MUST match two-chunk split:
    p_one = Inkling2StreamParser()
    d_one = p_one.feed(f"plain answer{ENDOFTEXT}")
    p_one.flush()
    p_two = Inkling2StreamParser()
    p_two.feed("plain answer")
    p_two.feed(ENDOFTEXT)
    p_two.flush()
    assert d_one.stopped and p_one.stopped and p_two.stopped
    assert "".join(p_one.full_content) == "plain answer"
    assert "".join(p_two.full_content) == "plain answer"


def test_effort_consistency_across_tool_loops_and_all_http_endpoints():
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving import http_app
    from models.inkling2_small.serving.anthropic_count_tokens_endpoint import normalize_count_tokens_body
    from models.inkling2_small.serving.anthropic_message_batches_bridge import _openai_body
    from models.inkling2_small.serving.chat_format import (
        coerce_effort_value,
        extract_current_turn_output_config_effort,
    )
    from models.inkling2_small.serving.openai_responses_stateful_bridge import StatefulResponsesBridgeV3
    from models.inkling2_small.tests.test_http_app_stabilization_e2e import Scheduler, make_app

    # 1. Out-of-range numeric strings raise ValueError even when strict_named=False:
    for bad in ("1.5", "-0.1", "nan", "inf"):
        with pytest.raises(ValueError):
            coerce_effort_value(bad, strict_named=False)

    # 2. Anthropic tool_use -> tool_result (+ <system-reminder>) loop preserves initiating turn effort:
    anth_loop = [
        {"role": "user", "content": "turn 1", "output_config": {"effort": "low"}},
        {"role": "assistant", "content": [{"type": "text", "text": "done 1"}]},
        {"role": "user", "content": "turn 2", "output_config": {"effort": "max"}},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                {"type": "text", "text": "<system-reminder>keep going</system-reminder>"},
            ],
        },
    ]
    assert extract_current_turn_output_config_effort(anth_loop) == "max"

    # 3. OpenAI tool_calls -> tool loop preserves initiating turn effort without leaking Turn 1:
    oai_loop = [
        {"role": "user", "content": "turn 1", "output_config": {"effort": "low"}},
        {"role": "assistant", "content": "done 1"},
        {"role": "user", "content": "turn 2", "output_config": {"effort": "xhigh"}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
    ]
    assert extract_current_turn_output_config_effort(oai_loop) == "xhigh"

    # Turn 2 without output_config STILL never inherits Turn 1's effort even through a Turn-2 tool loop:
    oai_loop_no_oc = [
        {"role": "user", "content": "turn 1", "output_config": {"effort": "low"}},
        {"role": "assistant", "content": "done 1"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
    ]
    assert extract_current_turn_output_config_effort(oai_loop_no_oc) is None

    # A brand-new substantive user message directly after an older tool_result MUST NOT inherit older turn effort:
    after_tool_new_user = [
        {"role": "user", "content": "turn 1", "output_config": {"effort": "max"}},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
        {"role": "user", "content": "completely new question"},
    ]
    assert extract_current_turn_output_config_effort(after_tool_new_user) is None

    # 4. `/v1/messages/count_tokens` accepts enabled+output_config.effort while rejecting bare enabled:
    body_en_oc = {
        "model": "m",
        "max_tokens": 64,
        "thinking": {"type": "enabled"},
        "output_config": {"effort": "max"},
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert normalize_count_tokens_body(body_en_oc)[2] == "max"
    assert http_app._anthropic_to_openai_messages(body_en_oc)[2] == "max"
    assert _openai_body(body_en_oc)["reasoning_effort"] == "max"

    # 5. `/v1/chat/completions` honors `thinking: {"type": "disabled"}` and `budget_tokens`:
    sched = Scheduler([{"content": "ok"}, {"done": True, "finish_reason": "stop", "prompt_tokens": 8, "completion_tokens": 1}])
    app = make_app(sched)
    with TestClient(app) as client:
        r_dis = client.post(
            "/v1/chat/completions",
            json={"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}},
        )
        r_bud = client.post(
            "/v1/chat/completions",
            json={"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 4096}},
        )
    assert r_dis.status_code == 200
    assert r_bud.status_code == 200
    assert "Thinking effort level: 0<|end_message|>" in "".join(chr(c) for c in sched.submissions[0][0])
    assert "Thinking effort level: 0.7<|end_message|>" in "".join(chr(c) for c in sched.submissions[1][0])

    # 6. `/v1/responses` accepts numeric effort, output_config, and alias-reuses prefix cache:
    bridge = StatefulResponsesBridgeV3()
    t1 = bridge.resolve_request({"input": "q1", "output_config": {"effort": "ultracode"}})
    assert t1.reasoning_effort == "max"
    rep = bridge.build_and_store_response(
        response_id="resp_alias", model="m", resolved=t1, content="a1", committed_token_ids=[10, 20]
    )
    t2 = bridge.resolve_request({"previous_response_id": rep["id"], "input": "q2", "reasoning": {"effort": 0.99}})
    assert t2.reasoning_effort == 0.99
    assert t2.prior_token_ids == (10, 20)


def test_cli_mixed_w3w4_manifest_detection_and_linewrapped_base64(tmp_path):
    import base64
    from models.inkling2_small.serving.cli import resolve_kv_mode
    from models.inkling2_small.serving.turn_continuity import _extract_image_bytes_from_part

    # 1. `.gguf` inside a path mentioning `odd4` MUST resolve to `hybrid_int4`, not `k8v4_for`:
    gguf_path = tmp_path / "odd4-workspace" / "inkling2.gguf"
    assert resolve_kv_mode("auto", max_batch_size=32, max_context=442368, model=str(gguf_path)) == "hybrid_int4"

    # 2. Local checkpoint dir with `manifest.json` is authoritative:
    ckpt_w3w4 = tmp_path / "clean_name_ckpt"
    ckpt_w3w4.mkdir()
    (ckpt_w3w4 / "manifest.json").write_text(json.dumps({"moe_sharding": "mixed_w3w4_tp4"}), encoding="utf-8")
    assert resolve_kv_mode("auto", max_batch_size=32, max_context=442368, model=str(ckpt_w3w4)) == "k8v4_for"

    ckpt_w4 = tmp_path / "odd4_parent" / "regular_w4"
    ckpt_w4.mkdir(parents=True)
    (ckpt_w4 / "manifest.json").write_text(json.dumps({"moe_sharding": "w4_tp4"}), encoding="utf-8")
    assert resolve_kv_mode("auto", max_batch_size=32, max_context=442368, model=str(ckpt_w4)) == "hybrid_int4"

    # 3. Line-wrapped base64 image decodes cleanly across continuity, `/v1/messages`, and `/v1/messages/count_tokens`,
    #    while non-whitespace garbage is strictly rejected everywhere:
    from models.inkling2_small.serving import http_app
    from models.inkling2_small.serving.anthropic_count_tokens_endpoint import normalize_count_tokens_body
    from models.inkling2_small.serving.turn_continuity import _decode_data_uri_or_b64

    payload = b"\x89PNG\r\n\x1a\n" + b"test-image-bytes" * 4
    b64 = base64.b64encode(payload).decode("ascii")
    wrapped = b64[:12] + "\n" + b64[12:24] + "\r\n" + b64[24:]
    got = _extract_image_bytes_from_part({"type": "image", "source": {"type": "base64", "data": wrapped}})
    assert got == payload

    anth_img_body = {
        "model": "m",
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": wrapped},
                    }
                ],
            }
        ],
    }
    msgs_out, _, _ = http_app._anthropic_to_openai_messages(anth_img_body, vision_encoder=object())
    assert msgs_out[0]["content"][0]["bytes"] == payload
    ct_msgs, _, _ = normalize_count_tokens_body(anth_img_body, vision_enabled=True)
    assert ct_msgs[0]["content"][0]["bytes"] == payload

    bad_b64 = "abc!@#=="
    assert _decode_data_uri_or_b64(bad_b64) is None
    bad_body = {
        "model": "m",
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": bad_b64},
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError):
        http_app._anthropic_to_openai_messages(bad_body, vision_encoder=object())
    with pytest.raises(ValueError):
        normalize_count_tokens_body(bad_body, vision_enabled=True)


def test_scheduler_thinking_force_close_returns_to_dspark_and_ignores_eos_when_requested():
    from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
    from models.inkling2_small.serving.chat_format import (
        CONTENT_TEXT,
        CONTENT_THINKING,
        CONTENT_TOOL_JSON,
        END_MESSAGE,
        END_SAMPLING,
        ENDOFTEXT,
        MSG_MODEL,
    )

    vocab = {
        1: MSG_MODEL,
        2: CONTENT_THINKING,
        3: CONTENT_TEXT,
        4: CONTENT_TOOL_JSON,
        5: END_MESSAGE,
        6: END_SAMPLING,
        7: ENDOFTEXT,
        10: "thought ",
        11: "answer ",
        12: f"literal {END_MESSAGE}{CONTENT_TEXT}",
        13: f"literal {ENDOFTEXT}",
    }

    class _Tok:
        def get_vocab(self):
            return {v: k for k, v in vocab.items()}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab.get(int(i), f"t{i}") for i in ids)

    class _MiniSession:
        def __init__(self, sid, toks):
            self.session_id = sid
            self.prefill_tokens = list(toks)
            self.prefill_pos = 0
            self.token_ids = list(toks)
            self.seq_len = len(toks)
            self.max_pages = 8
            self.page_table = [1]

    class _MiniEngine:
        def __init__(self):
            self.dspark_weights = object()
            self.max_slots = 4
            self.max_context = 4096
            self.page_size = 1024
            self.max_batch_size = 4
            self.draft_depth = 7
            self.supports_stochastic_dspark = True
            self.sessions = {}
            self.plain_calls = 0
            self.dspark_calls = 0
            self.first_tok = 2  # <|content_thinking|>
            self._next_script = [12] + [10] * 110 + [3] + [11] * 24 + [6]
            self._pos = 0

        def begin_prefill(self, sid, toks):
            s = _MiniSession(sid, toks)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid, *, temperature=0.0, top_p=1.0):
            s = self.sessions[sid]
            n = len(s.prefill_tokens) - s.prefill_pos
            s.prefill_pos = len(s.prefill_tokens)
            s.token_ids = list(s.prefill_tokens)
            s.seq_len = len(s.token_ids)
            return n, self.first_tok

        def _pop_tok(self):
            if self._pos < len(self._next_script):
                t = self._next_script[self._pos]
                self._pos += 1
                return t
            return 6

        def decode_step_plain(self, sids, inps, **kw):
            self.plain_calls += 1
            outs = []
            for sid, inp in zip(sids, inps):
                s = self.sessions[sid]
                s.token_ids.append(int(inp))
                s.seq_len += 1
                outs.append(self._pop_tok())
            return outs

        def decode_step_dspark(self, sids, inps, **kw):
            self.dspark_calls += 1
            res = []
            for sid, inp in zip(sids, inps):
                s = self.sessions[sid]
                s.token_ids.append(int(inp))
                s.seq_len += 1
                res.append([self._pop_tok(), self._pop_tok()])
            return res

        def close_session(self, sid):
            self.sessions.pop(sid, None)

    eng = _MiniEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, _Tok(), use_dspark=True, max_batch_size=4)
    try:
        assert sched._has_full_control_vocab is True
        # 0. Verify P1-1 lookahead guard holds when `force_plain_step_once=True` even after `thinking_forced_closed=True`:
        from types import SimpleNamespace
        fake_act = SimpleNamespace(
            pending_force_end_thinking=False,
            force_plain_step_once=True,
            in_thinking_block=False,
            thinking_forced_closed=True,
            req=SimpleNamespace(max_tokens=200),
            tpu_emitted_tokens=100,
        )
        assert sched._holds_lookahead_for_thinking_guard([fake_act]) is True
        fake_act.force_plain_step_once = False
        assert sched._holds_lookahead_for_thinking_guard([fake_act]) is False

        # 1. Thinking loop force-close MUST return to DSpark after 1 plain refresh step (never stuck in plain):
        _, q1 = sched.submit(
            [1],
            max_tokens=200,
            temperature=0.0,
            top_p=1.0,
        )
        items = []
        while (it := q1.get(timeout=5.0)) is not None:
            items.append(it)
        reasoning_text = "".join(x.get("reasoning", "") for x in items)
        # Token 12 decoded to literal `<|end_message|><|content_text|>` — MUST stay inside reasoning!
        assert f"literal {END_MESSAGE}{CONTENT_TEXT}" in reasoning_text
        # Loop guard MUST have triggered force-close and returned immediately to DSpark after 1 plain refresh step:
        assert sched.forced_thinking_closes.get("loop", 0) >= 1
        assert eng.plain_calls == 1
        assert eng.dspark_calls >= 10

        # 2. `ignore_eos=True` MUST NOT halt on decoded `<|endoftext|>` token 13 or stop token 6:
        eng.first_tok = 3  # <|content_text|>
        eng._next_script = [13, 6, 11, 11, 11, 11]
        eng._pos = 0
        _, q2 = sched.submit(
            [1],
            max_tokens=5,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        items2 = []
        while (it := q2.get(timeout=5.0)) is not None:
            items2.append(it)
        done2 = [x for x in items2 if x.get("done")]
        assert done2 and done2[-1]["finish_reason"] == "length"
        assert done2[-1]["completion_tokens"] == 5
    finally:
        sched.stop()


def test_async_lookahead_ignore_eos_mixed_batch_and_missing_stop_vocab_fallback():
    import jax.numpy as jnp
    import numpy as np
    from models.inkling2_small.serving.async_decode_pipeline import (
        PLAIN_META_HDR,
        PipelineBatchSignature,
        advance_dspark_meta_on_device,
        advance_plain_meta_on_device,
        dspark_meta_layout,
    )
    from models.inkling2_small.serving.chat_format import (
        CONTENT_TEXT,
        CONTENT_THINKING,
        CONTENT_TOOL_JSON,
        END_MESSAGE,
        END_SAMPLING,
        ENDOFTEXT,
        MSG_MODEL,
    )
    from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler

    # 1. Real 6-method async pipeline test exercising `meta[:, 3]` bit-1 `ignore_eos` + `advance_*_meta_on_device`:
    vocab = {
        1: MSG_MODEL,
        2: CONTENT_THINKING,
        3: CONTENT_TEXT,
        4: CONTENT_TOOL_JSON,
        5: END_MESSAGE,
        6: END_SAMPLING,
        7: ENDOFTEXT,
        10: "thought ",
        11: "post_eos ",
        12: "ok ",
    }

    class _Tok:
        def get_vocab(self):
            return {v: k for k, v in vocab.items()}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab.get(int(i), f"t{i}") for i in ids)

    class _Sess:
        def __init__(self, sid, toks, slot_id):
            self.session_id = sid
            self.slot_id = slot_id
            self.prefill_tokens = list(toks)
            self.prefill_pos = 0
            self.token_ids = list(toks)
            self.seq_len = len(toks)
            self.max_pages = 8
            self.page_table = [1, 2]

    class _AsyncPipelineEngine:
        def __init__(self):
            self.dspark_weights = object()
            self.max_slots = 4
            self.max_context = 4096
            self.page_size = 1024
            self.max_batch_size = 4
            self.draft_depth = 1  # verify_q = 2
            self.supports_stochastic_dspark = True
            self.stop_token_ids = (6, 7)
            self.sessions = {}
            self._next_slot = 0
            self.plain_submits = 0
            self.dspark_submits = 0
            self.scripts = {}  # sid -> list[int]
            self.first_toks = {}  # prompt0 -> int
            self.committed_lens = {}

        def begin_prefill(self, sid, toks):
            s = _Sess(sid, toks, self._next_slot)
            self._next_slot += 1
            self.sessions[sid] = s
            tag = int(toks[0])
            if tag == 100:
                # Normal request: emits EOS (6) on step 0, would emit 11 if not stopped
                self.scripts[sid] = [6, 11, 11, 11]
            elif tag == 200:
                # ignore_eos request: emits EOS (6) on step 0, then real post-EOS tokens 11, 11, 11, 11
                self.scripts[sid] = [6, 11, 11, 11, 11, 11]
            else:
                # Thinking loop force-close request (async pipeline!)
                self.scripts[sid] = [10] * 104 + [3, 12, 12, 12, 12, 6]
            return s

        def prefill_one_chunk(self, sid, *, temperature=0.0, top_p=1.0):
            s = self.sessions[sid]
            n = len(s.prefill_tokens) - s.prefill_pos
            s.prefill_pos = len(s.prefill_tokens)
            s.token_ids = list(s.prefill_tokens)
            s.seq_len = len(s.token_ids)
            tag = int(s.prefill_tokens[0])
            return n, self.first_toks.get(tag, 3)

        def _pop(self, sid):
            sc = self.scripts[sid]
            return sc.pop(0) if sc else 12

        def _run_plain_meta(self, sig, meta_j):
            self.plain_submits += 1
            meta_np = np.asarray(meta_j)
            bsz = int(meta_np.shape[0])
            valid = meta_np[:, 3] != 0
            row_ignore_eos = (meta_np[:, 3] & 2) != 0
            toks = np.zeros((bsz,), dtype=np.int32)
            for i in range(len(sig.session_ids)):
                if valid[i]:
                    toks[i] = self._pop(sig.session_ids[i])
                else:
                    toks[i] = 0  # padding token when device cleared valid_batch!
            toks_j = jnp.asarray(toks, dtype=jnp.int32)
            eos_hit = (toks_j == 6) | (toks_j == 7)
            hit_stop = eos_hit & (~jnp.asarray(row_ignore_eos, dtype=jnp.bool_))
            next_meta = advance_plain_meta_on_device(
                meta_j, toks_j, page_size=1024, meta_hdr=PLAIN_META_HDR, hit_stop=hit_stop
            )
            return toks_j, next_meta

        def submit_plain_step(self, sids, inps, *, temperatures=None, top_ps=None, ignore_eos=None, **kw):
            n_act = len(sids)
            meta = np.zeros((n_act, PLAIN_META_HDR + 2), dtype=np.int32)
            for i, sid in enumerate(sids):
                s = self.sessions[sid]
                p = len(s.token_ids)
                meta[i, 0] = int(inps[i])
                meta[i, 1] = p
                meta[i, 2] = s.slot_id
                meta[i, 3] = 3 if (ignore_eos is not None and bool(ignore_eos[i])) else 1
                meta[i, 4] = p + 1
                meta[i, 5] = s.page_table[0]
                meta[i, 6] = p % 1024
                meta[i, PLAIN_META_HDR : PLAIN_META_HDR + 2] = s.page_table[:2]
            sig = PipelineBatchSignature(
                mode="plain",
                session_ids=tuple(sids),
                temperatures=(0.0,) * n_act,
                top_ps=(1.0,) * n_act,
                shared_p=0,
                b_pad=n_act,
                pb=2,
                verify_q=1,
                stochastic_mode="greedy",
            )
            toks_j, next_meta = self._run_plain_meta(sig, jnp.asarray(meta))
            return sig, toks_j, next_meta

        def submit_plain_step_from_meta(self, sig, meta_dev):
            return self._run_plain_meta(sig, meta_dev)

        def commit_plain_materialized(self, sids, inps, emitted_tuples, **kw):
            for sid, inp, em in zip(sids, inps, emitted_tuples):
                s = self.sessions.get(sid)
                if s is not None:
                    s.token_ids.append(int(inp))
                    s.seq_len = len(s.token_ids)
                    self.committed_lens[sid] = len(s.token_ids)

        def _run_dspark_meta(self, sig, meta_j):
            self.dspark_submits += 1
            vq = 2
            meta_np = np.asarray(meta_j)
            bsz = int(meta_np.shape[0])
            valid = meta_np[:, 3] != 0
            row_ignore_eos = (meta_np[:, 3] & 2) != 0
            em = np.zeros((bsz, vq), dtype=np.int32)
            n_acc = np.ones((bsz,), dtype=np.int32)
            for i in range(len(sig.session_ids)):
                if valid[i]:
                    t0 = self._pop(sig.session_ids[i])
                    t1 = self._pop(sig.session_ids[i])
                    em[i, 0] = t0
                    em[i, 1] = t1
                    n_acc[i] = 2
                else:
                    em[i, :] = 0
                    n_acc[i] = 1
            em_j = jnp.asarray(em, dtype=jnp.int32)
            n_acc_j = jnp.asarray(n_acc, dtype=jnp.int32)
            is_stop = ((em_j == 6) | (em_j == 7)) & (~jnp.asarray(row_ignore_eos, dtype=jnp.bool_)[:, None])
            j_idx = jnp.arange(vq, dtype=jnp.int32)[None, :]
            first_stop_p1 = jnp.min(jnp.where(is_stop, j_idx + 1, vq), axis=1)
            n_acc_j = jnp.where(jnp.asarray(valid), jnp.minimum(n_acc_j, first_stop_p1), jnp.int32(1))
            hit_stop = jnp.any(is_stop & (j_idx < n_acc_j[:, None]), axis=1)
            next_meta = advance_dspark_meta_on_device(
                meta_j, em_j, n_acc_j, verify_q=vq, page_size=1024, hit_stop=hit_stop
            )
            return em_j, n_acc_j, next_meta

        def submit_dspark_step(self, sids, ancs, *, temperatures=None, top_ps=None, ignore_eos=None, **kw):
            n_act = len(sids)
            vq = 2
            c_base, meta_hdr = dspark_meta_layout(vq)
            meta = np.zeros((n_act, meta_hdr + 2), dtype=np.int32)
            for i, sid in enumerate(sids):
                s = self.sessions[sid]
                p0 = len(s.token_ids)
                meta[i, 0] = int(ancs[i])
                meta[i, 1] = p0
                meta[i, 2] = s.slot_id
                meta[i, 3] = 3 if (ignore_eos is not None and bool(ignore_eos[i])) else 1
                for j in range(vq):
                    meta[i, 4 + j] = s.page_table[0]
                    meta[i, 4 + vq + j] = (p0 + j) % 1024
                meta[i, meta_hdr : meta_hdr + 2] = s.page_table[:2]
            sig = PipelineBatchSignature(
                mode="dspark",
                session_ids=tuple(sids),
                temperatures=(0.0,) * n_act,
                top_ps=(1.0,) * n_act,
                shared_p=0,
                b_pad=n_act,
                pb=2,
                verify_q=vq,
                stochastic_mode="greedy",
            )
            em_j, n_acc_j, next_meta = self._run_dspark_meta(sig, jnp.asarray(meta))
            return sig, em_j, n_acc_j, next_meta

        def submit_dspark_step_from_meta(self, sig, meta_dev):
            return self._run_dspark_meta(sig, meta_dev)

        def commit_dspark_materialized(self, sids, ancs, emitted_tuples, **kw):
            for sid, anc, em in zip(sids, ancs, emitted_tuples):
                s = self.sessions.get(sid)
                if s is not None:
                    s.token_ids.append(int(anc))
                    if len(em) > 1:
                        s.token_ids.extend(int(t) for t in em[:-1])
                    s.seq_len = len(s.token_ids)
                    self.committed_lens[sid] = len(s.token_ids)

        def close_session(self, sid, **kw):
            self.sessions.pop(sid, None)

    eng = _AsyncPipelineEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, _Tok(), use_dspark=True, max_batch_size=4)
    try:
        assert sched._supports_async_pipeline is True
        # Mixed batch `[normal, ignore_eos]` under async lookahead:
        rid_norm, q_norm = sched.submit([100], max_tokens=6, temperature=0.0, top_p=1.0, ignore_eos=False)
        rid_ig, q_ig = sched.submit([200], max_tokens=5, temperature=0.0, top_p=1.0, ignore_eos=True)
        out_norm, out_ig = [], []
        while (it := q_norm.get(timeout=5.0)) is not None:
            out_norm.append(it)
        while (it := q_ig.get(timeout=5.0)) is not None:
            out_ig.append(it)
        done_norm = [x for x in out_norm if x.get("done")][-1]
        done_ig = [x for x in out_ig if x.get("done")][-1]
        assert done_norm["finish_reason"] == "stop"
        assert done_ig["finish_reason"] == "length"
        assert done_ig["completion_tokens"] == 5
        ig_text = "".join(x.get("content", "") for x in out_ig)
        # MUST receive real post-EOS tokens (`post_eos`), NEVER padding `t0`!
        assert "post_eos" in ig_text and "t0" not in ig_text
        # KV state for `ignore_eos` session MUST have advanced across the post-EOS steps:
        ig_sid = f"sess-{rid_ig}"
        assert eng.committed_lens[ig_sid] >= 4

        # Thinking loop force-close through the REAL 6-method async pipeline returns to DSpark after 1 plain step:
        eng.plain_submits = 0
        eng.dspark_submits = 0
        eng.first_toks[300] = 2  # <|content_thinking|>
        _, q_loop = sched.submit([300], max_tokens=200, temperature=0.0, top_p=1.0)
        loop_items = []
        while (it := q_loop.get(timeout=5.0)) is not None:
            loop_items.append(it)
        assert sched.forced_thinking_closes.get("loop", 0) >= 1
        assert eng.plain_submits == 1
        assert eng.dspark_submits >= 10
    finally:
        sched.stop()

    # 2. Structural-only tokenizer (5 structural tags, EMPTY stop set) MUST keep textual EOS stopping active:
    vocab_no_stop = {
        1: MSG_MODEL,
        2: CONTENT_THINKING,
        3: CONTENT_TEXT,
        4: CONTENT_TOOL_JSON,
        5: END_MESSAGE,
        10: "hello ",
        11: ENDOFTEXT,
    }

    class _NoStopTok:
        def get_vocab(self):
            # Intentionally expose the 5 structural tags but omit stop markers from vocab
            return {v: k for k, v in vocab_no_stop.items() if v != ENDOFTEXT}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab_no_stop.get(int(i), "") for i in ids)

    class _SyncNoStopEngine:
        def __init__(self):
            self.max_slots = 2
            self.max_context = 4096
            self.sessions = {}
            self._script = [10, 11, 10, 10, 10]

        def begin_prefill(self, sid, toks):
            s = _Sess(sid, toks, 0)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid, *, temperature=0.0, top_p=1.0):
            s = self.sessions[sid]
            s.prefill_pos = len(s.prefill_tokens)
            return len(s.prefill_tokens), 3

        def decode_step_plain(self, sids, inps, **kw):
            return [self._script.pop(0) if self._script else 10 for _ in sids]

        def close_session(self, sid, **kw):
            self.sessions.pop(sid, None)

    sched_ns = AsyncLiveTPUv3Scheduler(_SyncNoStopEngine(), _NoStopTok(), use_dspark=False, max_batch_size=2)
    try:
        assert sched_ns._stop_token_ids == frozenset()
        assert sched_ns._has_full_control_vocab is False
        _, q_ns = sched_ns.submit([1], max_tokens=20, temperature=0.0, top_p=1.0)
        ns_items = []
        while (it := q_ns.get(timeout=5.0)) is not None:
            ns_items.append(it)
        done_ns = [x for x in ns_items if x.get("done")][-1]
        assert done_ns["finish_reason"] == "stop"
        assert "".join(x.get("content", "") for x in ns_items) == "hello "
    finally:
        sched_ns.stop()
