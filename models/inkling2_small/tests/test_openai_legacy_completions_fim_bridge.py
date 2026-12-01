from dataclasses import replace
import json
import math
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import openai_legacy_completions_fim_bridge as legacy
from models.inkling2_small.serving.logprobs_calibration_streamer import (
    StreamingLogprobsAssemblerV3,
    TopTokenLogprob,
)

Bridge = legacy.LegacyCompletionsAndFIMBridgeV3


def test_resolves_raw_prompt_without_chat_wrapping_and_preserves_echo():
    bridge = Bridge()
    plain = bridge.resolve_request({"prompt": "\n  x"})
    assert isinstance(plain, legacy.ResolvedCompletionRequestV3)
    assert plain.mode == "raw_text"
    assert plain.rendered_prompt_text == "\n  x"
    assert plain.echo_prefix_text == ""
    assert plain.pretokenized_ids is None and plain.suffix_text is None
    assert plain.max_tokens == 16
    assert plain.temperature is plain.top_p is plain.logprobs_top_k is None
    assert plain.stop_sequences == () and not plain.echo and not plain.stream

    request = bridge.resolve_request({
        "prompt": "café", "echo": True, "stream": True, "max_tokens": 10,
        "stop": ["\n", "END"], "logprobs": 5, "temperature": 0.0, "top_p": 0.95,
    })
    assert request.echo_prefix_text == request.rendered_prompt_text == "café"
    assert request.stop_sequences == ("\n", "END")
    assert (request.max_tokens, request.logprobs_top_k, request.temperature, request.top_p) == (10, 5, 0, 0.95)
    assert request.echo and request.stream


def test_raw_ids_are_passed_through_without_inventing_a_decoded_echo():
    bridge = Bridge()
    source = [0, 201_087, 40]
    request = bridge.resolve_request({"prompt": source, "echo": True, "logprobs": 0, "stop": "done"})
    assert request.mode == "token_ids"
    assert request.rendered_prompt_text is None
    assert request.pretokenized_ids == (0, 201_087, 40)
    assert request.echo and request.echo_prefix_text == ""
    assert request.stop_sequences == ("done",) and request.logprobs_top_k == 0
    source[0] = 99
    assert request.pretokenized_ids[0] == 0
    assert bridge.resolve_request({"prompt": (3, 4)}, max_vocab_id=4).pretokenized_ids == (3, 4)


@pytest.mark.parametrize("prefix", ["def f():\n    ", ""])
def test_fim_renders_prefix_suffix_middle_in_exact_order(prefix):
    bridge = Bridge()
    request = bridge.resolve_request({"prompt": prefix, "suffix": "\nreturn"})
    assert request.mode == "fim_infill"
    assert request.rendered_prompt_text == f"<|fim_prefix|>{prefix}<|fim_suffix|>\nreturn<|fim_middle|>"
    assert request.suffix_text == "\nreturn"
    assert request.echo_prefix_text == "" and request.pretokenized_ids is None

    custom = bridge.resolve_request({"prompt": prefix, "suffix": "end"}, fim_Tokens=("<p>", "<s>", "<m>"))
    assert custom.rendered_prompt_text == f"<p>{prefix}<s>end<m>"


def test_empty_suffix_does_not_force_fim():
    request = Bridge().resolve_request({"prompt": "text", "suffix": "", "echo": True})
    assert request.mode == "raw_text"
    assert request.echo_prefix_text == "text"


@pytest.mark.parametrize("prompt", [["first", "second"], [[1, 2], [3, 4]], ["only one"]])
def test_batched_prompts_point_callers_to_the_batches_endpoint(prompt):
    with pytest.raises(ValueError, match="batched prompt arrays are not supported; submit single prompt or use /v1/batches"):
        Bridge().resolve_request({"prompt": prompt})


@pytest.mark.parametrize("body", [
    {},
    {"prompt": ""},
    {"prompt": "", "suffix": ""},
    {"prompt": []},
    {"prompt": b"raw bytes"},
    {"prompt": [True]},
    {"prompt": [-1]},
    {"prompt": [201_088]},
    {"prompt": [1.0]},
    {"prompt": [1], "suffix": "tail"},
    {"prompt": "prefix", "suffix": "tail", "echo": True},
    {"prompt": "prefix", "suffix": 4},
    {"prompt": "x", "max_tokens": 0},
    {"prompt": "x", "max_tokens": True},
    {"prompt": "x", "logprobs": False},
    {"prompt": "x", "logprobs": -1},
    {"prompt": "x", "logprobs": 6},
    {"prompt": "x", "logprobs": 1.5},
    {"prompt": "x", "stop": ""},
    {"prompt": "x", "stop": [1]},
    {"prompt": "x", "stop": ["x", ""]},
    {"prompt": "x", "stop": ["x"] * 5},
])
def test_invalid_legacy_requests_are_rejected(body):
    with pytest.raises(ValueError):
        Bridge().resolve_request(body)


def test_legacy_logprobs_use_real_entries_and_unicode_character_offsets():
    assembler = StreamingLogprobsAssemblerV3({1: "😀", 2: "x終", 3: "é"}.__getitem__, top_logprobs=2)
    first = assembler.append_step(1, [1, 2], [3.0, 2.0])
    second = assembler.append_step(2, [3, 2], [4.0, 3.0])
    payload = Bridge().format_legacy_logprobs([first, second], initial_text_offset=6)

    assert payload == {
        "tokens": ["😀", "x終"],
        "token_logprobs": [first.logprob, second.logprob],
        "top_logprobs": [
            {"😀": first.top_logprobs[0].logprob, "x終": first.top_logprobs[1].logprob},
            {"é": second.top_logprobs[0].logprob, "x終": second.top_logprobs[1].logprob},
        ],
        "text_offset": [6, 7],
    }
    assert Bridge().format_legacy_logprobs([]) == {
        "tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": [],
    }


def test_unrepresentable_probs_and_duplicate_display_pieces_are_json_safe():
    assembler = StreamingLogprobsAssemblerV3(str)
    entry = assembler.append_step(3, [3], [0.0])
    entry = replace(entry, logprob=-math.inf, top_logprobs=(
        TopTokenLogprob("�", 1, -2.0, (240,)),
        TopTokenLogprob("�", 2, -3.0, (192,)),
        TopTokenLogprob("other", 4, -math.inf, ()),
    ))
    payload = Bridge().format_legacy_logprobs([entry])
    assert payload["token_logprobs"] == [-9999.0]
    assert payload["top_logprobs"] == [{"�": -2.0, "other": -9999.0}]
    json.dumps(payload, allow_nan=False)


def test_completion_response_echoes_once_and_does_not_bill_echo_tokens_as_completion():
    bridge = Bridge()
    logprobs = bridge.format_legacy_logprobs([])
    reply = bridge.format_completion_response(
        request_id="cmpl_1", model="model", created=17, text="tail", finish_reason="length",
        prompt_tokens=15, completion_tokens=3, cached_tokens=8,
        echo_prefix_text="start", logprobs_payload=logprobs,
    )
    assert reply == {
        "id": "cmpl_1", "model": "model", "created": 17, "object": "text_completion",
        "choices": [{"index": 0, "text": "starttail", "finish_reason": "length", "logprobs": logprobs}],
        "usage": {
            "prompt_tokens": 15, "completion_tokens": 3, "total_tokens": 18,
            "prompt_tokens_details": {"cached_tokens": 8},
        },
    }


def test_sse_chunks_have_legacy_choices_and_optional_usage():
    bridge = Bridge()
    args = dict(request_id="cmpl_1", model="model", created=17)
    first = bridge.format_sse_chunk(**args, text_delta="結果\n")
    assert first.startswith(b"data: ") and first.endswith(b"\n\n")
    data = json.loads(first[6:])
    assert data["object"] == "text_completion"
    assert data["choices"] == [{"index": 0, "text": "結果\n", "finish_reason": None, "logprobs": None}]
    assert "usage" not in data

    usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    last = bridge.format_sse_chunk(**args, text_delta="", finish_reason="stop", usage=usage)
    payload = json.loads(last[6:])
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"] == usage


def test_cython_translates_legacy_completions_bridge_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(legacy.__file__).name
    shutil.copyfile(legacy.__file__, source)
    cythonize(
        [Extension("_openai_legacy_completions_fim_bridge_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()


def test_http_v1_completions_endpoint_raw_fim_tokens_stream_and_idempotency():
    import queue as std_queue
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app

    submitted_prompts: list[list[int]] = []

    def fake_submit(prompt_tokens, *, max_tokens, temperature, top_p, stop_strings, **_kwargs):
        submitted_prompts.append(list(prompt_tokens))
        q: std_queue.Queue = std_queue.Queue()
        q.put({"content": "x + 1"})
        q.put({
            "done": True,
            "finish_reason": "stop",
            "prompt_tokens": len(prompt_tokens),
            "cached_tokens": 0,
            "completion_tokens": 2,
        })
        q.put(None)
        return f"req_{len(submitted_prompts)}", q

    fake_sched = SimpleNamespace(
        engine=SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None),
        use_dspark=False,
        _active={},
        _prefilling={},
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=fake_submit,
    )
    fake_tok = SimpleNamespace(
        get_vocab_size=lambda: 201_088,
        encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[ord(c) % 2000 + 1 for c in text]),
    )
    app = build_v3_app(fake_sched, fake_tok, model_id="inkling-v3", max_context=8192)
    with TestClient(app) as client:
        # 1. Raw prompt + echo=True + Idempotency-Key
        r1 = client.post(
            "/v1/completions",
            headers={"Idempotency-Key": "idem-cmpl-1"},
            json={"prompt": "return ", "echo": True, "max_tokens": 8, "logprobs": 2},
        )
        assert r1.status_code == 200, r1.text
        body1 = r1.json()
        assert body1["object"] == "text_completion"
        assert body1["choices"][0]["text"] == "return x + 1"
        assert body1["choices"][0]["logprobs"]["tokens"] == []

        # Replay via Idempotency-Key should not invoke scheduler.submit a second time
        r1_replay = client.post(
            "/v1/completions",
            headers={"Idempotency-Key": "idem-cmpl-1"},
            json={"prompt": "return ", "echo": True, "max_tokens": 8, "logprobs": 2},
        )
        assert r1_replay.status_code == 200
        assert r1_replay.headers.get("X-Torad-Idempotency-Replayed") == "true"
        assert len(submitted_prompts) == 1

        # 2. Pre-tokenized IDs prompt
        r2 = client.post("/v1/completions", json={"prompt": [11, 22, 33], "max_tokens": 4})
        assert r2.status_code == 200
        assert submitted_prompts[-1] == [11, 22, 33]
        assert r2.json()["choices"][0]["text"] == "x + 1"

        # 3. FIM suffix infilling + SSE stream
        r3 = client.post(
            "/v1/completions",
            json={"prompt": "def inc(x):\n    return ", "suffix": "\n", "stream": True, "max_tokens": 6},
        )
        assert r3.status_code == 200
        lines = [ln for ln in r3.text.splitlines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        assert "".join(c["choices"][0]["text"] for c in chunks) == "x + 1"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # 4. Batched prompt array -> 400
        r4 = client.post("/v1/completions", json={"prompt": ["a", "b"]})
        assert r4.status_code == 400
        assert "/v1/batches" in r4.json()["error"]["message"]

        # 5. Metrics exposes qos_admission_queue
        m = client.get("/metrics").json()
        assert "qos_admission_queue" in m
        assert m["qos_admission_queue"]["queued_total"] == 0


def test_token_id_echo_uses_supplied_decoder_only_when_requested():
    seen = []

    def decode(ids):
        seen.append(tuple(ids))
        return " \n🐈"

    enabled = Bridge.resolve_request({"prompt": [4, 17], "echo": True}, decode_tokens_fn=decode)
    disabled = Bridge.resolve_request({"prompt": [4, 17]}, decode_tokens_fn=decode)
    assert enabled.pretokenized_ids == (4, 17)
    assert enabled.echo_prefix_text == " \n🐈" and disabled.echo_prefix_text == ""
    assert seen == [(4, 17)]
