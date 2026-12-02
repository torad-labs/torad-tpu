from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import protocol_message_canonicalizer as canonical
from models.inkling2_small.serving.chat_format import render_inkling2_prompt

Canonicalizer = canonical.ProtocolMessageCanonicalizerV3


def test_developer_roles_merge_only_the_leading_system_preamble():
    source = [
        {"role": "system", "content": "  First "},
        {"role": "developer", "content": [{"type": "input_text", "text": "Second\n"}]},
        {"role": "system", "content": "Third"},
        {"role": "user", "content": "question"},
        {"role": "developer", "content": "late instructions"},
        {"role": "system", "content": "later still"},
    ]
    result = Canonicalizer().canonicalize_openai_messages(source)
    assert result.messages == (
        {"role": "system", "content": "  First \n\nSecond\n\n\nThird"},
        {"role": "user", "content": "question"},
        {"role": "system", "content": "late instructions"},
        {"role": "system", "content": "later still"},
    )
    assert (result.developer_roles_mapped, result.content_arrays_flattened, result.merged_system_messages) == (2, 1, 2)
    prompt = render_inkling2_prompt(result.messages)
    assert prompt.startswith("<|message_system|><|content_text|>  First \n\nSecond\n\n\nThird<|end_message|>")
    assert prompt.index("question") < prompt.index("late instructions")
    assert source[1]["role"] == "developer"


def test_parts_flatten_verbatim_with_configurable_separator():
    source = [{
        "role": "assistant",
        "content": [
            {"type": "text", "text": "  begin"},
            {"type": "input_text", "text": "\tinput "},
            {"type": "output_text", "text": "😀"},
            {"type": "refusal", "refusal": "\nno  "},
        ],
    }]
    normalizer = Canonicalizer()
    default = normalizer.canonicalize_openai_messages(source)
    assert default.messages[0]["content"] == "  begin\n\tinput \n😀\n\nno  "
    seamless = normalizer.canonicalize_openai_messages(source, part_separator="")
    assert seamless.messages[0]["content"] == "  begin\tinput 😀\nno  "
    custom = normalizer.canonicalize_openai_messages(source, part_separator=" → ")
    assert custom.messages[0]["content"] == "  begin → \tinput  → 😀 → \nno  "
    assert all(result.content_arrays_flattened == 1 for result in (default, seamless, custom))


def test_tool_result_parts_and_assistant_tool_only_content_render_cleanly():
    call = {"id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": {"key": "x"}}}
    source = [
        {"role": "user", "content": None},
        {"role": "assistant", "content": None, "tool_calls": [call], "reasoning_content": "check"},
        {"role": "tool", "tool_call_id": "call_a", "name": "lookup", "content": (
            {"type": "input_text", "text": " line 1 "}, {"type": "text", "text": "line 2"},
        )},
        {"role": "assistant", "content": None, "tool_calls": []},
    ]
    result = Canonicalizer().canonicalize_openai_messages(source)
    assert result.messages[0]["content"] == result.messages[3]["content"] == ""
    assert result.messages[1]["content"] is None
    assert result.messages[1]["reasoning_content"] == "check"
    assert result.messages[2] == {
        "role": "tool", "tool_call_id": "call_a", "name": "lookup", "content": " line 1 \nline 2",
    }
    prompt = render_inkling2_prompt(result.messages)
    assert "<|message_model|><|content_thinking|>check<|end_message|>" in prompt
    assert '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"key":"x"}}' in prompt
    assert "<|message_tool|>lookup<|content_text|> line 1 \nline 2<|end_message|>" in prompt
    result.messages[1]["tool_calls"][0]["function"]["arguments"]["key"] = "detached"
    assert call["function"]["arguments"]["key"] == "x"


def test_merge_is_optional_and_does_not_discard_distinct_message_metadata():
    source = [
        {"role": "system", "name": "ops", "content": "one"},
        {"role": "developer", "name": "ops", "content": "two"},
        {"role": "developer", "name": "app", "content": "three"},
    ]
    normalizer = Canonicalizer()
    merged = normalizer.canonicalize_openai_messages(source)
    assert merged.messages == (
        {"role": "system", "name": "ops", "content": "one\n\ntwo"},
        {"role": "system", "name": "app", "content": "three"},
    )
    assert merged.merged_system_messages == 1
    separate = normalizer.canonicalize_openai_messages(source, merge_consecutive_system=False)
    assert [msg["content"] for msg in separate.messages] == ["one", "two", "three"]
    assert separate.merged_system_messages == 0 and separate.developer_roles_mapped == 2


@pytest.mark.parametrize("kind", [
    "image_url", "input_image", "image", "input_audio", "audio", "file", "input_file", "video", "unknown",
])
def test_unsupported_modalities_fail_with_wire_role_and_index(kind):
    normalizer = Canonicalizer()
    with pytest.raises(canonical.UnsupportedModalityError) as raised:
        normalizer.canonicalize_openai_messages([
            {"role": "system", "content": "first"},
            {"role": "developer", "content": [{"type": kind, "payload": "not retained"}]},
        ])
    error = raised.value
    assert error.modality_type == kind and error.role == "developer" and error.message_index == 1
    assert normalizer.stats()["unsupported_modality_rejections"] == 1
    assert "not retained" not in repr(normalizer.stats())


def test_opt_out_keeps_text_and_drops_unsupported_parts_without_placeholders():
    result = Canonicalizer().canonicalize_openai_messages([
        {"role": "user", "content": [
            {"type": "text", "text": "first"},
            {"type": "file", "file": {"filename": "not retained"}},
            {"type": "text", "text": "last"},
        ]},
    ], reject_non_text_modalities=False)
    assert result.messages == ({"role": "user", "content": "first\nlast"},)
    assert "<|content_image|>" not in render_inkling2_prompt(result.messages)


@pytest.mark.parametrize("message", [
    None, {}, "not a mapping", {"role": "moderator", "content": "x"},
    {"role": "user", "content": {"type": "text", "text": "not an array"}},
    {"role": "user", "content": [{"type": "text", "text": False}]},
    {"role": "assistant", "content": [{"type": "refusal", "text": "not the refusal field"}]},
])
def test_rejects_malformed_messages_and_text_parts(message):
    with pytest.raises(ValueError):
        Canonicalizer().canonicalize_openai_messages([message])


def test_shared_instance_counts_concurrent_transcripts_without_storing_contents():
    normalizer = Canonicalizer()

    def run(i):
        return normalizer.canonicalize_openai_messages([
            {"role": "developer", "content": [{"type": "text", "text": f"private-content-{i}"}]},
            {"role": "system", "content": "second"},
        ]).messages[0]["content"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(run, range(60))) == [f"private-content-{i}\n\nsecond" for i in range(60)]
    stats = normalizer.stats()
    assert stats["developer_roles_mapped"] == stats["content_arrays_flattened"] == stats["merged_system_messages"] == 60
    assert stats["transcripts_canonicalized"] == 60
    assert all(isinstance(value, int) for value in stats.values())
    stats["transcripts_canonicalized"] = -1
    assert normalizer.stats()["transcripts_canonicalized"] == 60


def test_cython_translates_canonicalizer_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(canonical.__file__)
    assert source.read_text().splitlines()[0] == "# cython: annotation_typing=False"
    target = tmp_path / "protocol_canonicalizer.c"
    subprocess.run(
        [
            sys.executable, "-m", "cython", "-3", "-X",
            "annotation_typing=False,binding=True,embedsignature=False",
            "-o", str(target), str(source),
        ],
        check=True, capture_output=True, text=True,
    )
    with target.open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()


def test_http_chat_completions_accepts_developer_and_multipart_and_rejects_image_url():
    import queue as std_queue
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app

    encoded_texts: list[str] = []

    def fake_encode(text, add_special_tokens=False):
        encoded_texts.append(text)
        return SimpleNamespace(ids=[1, 2, 3, 4])

    def fake_submit(prompt_tokens, **_kwargs):
        q: std_queue.Queue = std_queue.Queue()
        q.put({"content": "ack"})
        q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 1})
        q.put(None)
        return "req_mc", q

    fake_sched = SimpleNamespace(
        engine=SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None),
        use_dspark=False, _active={}, _prefilling={}, _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True), submit=fake_submit,
    )
    fake_tok = SimpleNamespace(get_vocab_size=lambda: 201_088, encode=fake_encode)
    app = build_v3_app(fake_sched, fake_tok, model_id="inkling-v3", max_context=8192)
    with TestClient(app) as client:
        ok = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "developer", "content": "Follow strict policy."},
                    {"role": "user", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]},
                ]
            },
        )
        assert ok.status_code == 200
        assert any("Follow strict policy." in t and "Part A\nPart B" in t for t in encoded_texts)

        img_req = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}
                ]
            },
        )
        assert img_req.status_code == 200
        assert any("image_url omitted" in t for t in encoded_texts)
