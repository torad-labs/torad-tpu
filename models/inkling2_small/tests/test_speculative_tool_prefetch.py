"""Verify speculative prompt assembly against the Inkling 2 renderer."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import shutil
import sys
import threading
from zlib import crc32

import pytest

from models.inkling2_small.serving import speculative_tool_prefetch as prefetch
from models.inkling2_small.serving.chat_format import (
    _format_thinking_effort,
    render_inkling2_prompt,
)


_SPECIAL = re.compile(r"(<\|[a-z0-9_]+\|>)")
_USER = {"role": "user", "content": "Read the source."}
_TOOLS = [{"type": "function", "function": {
    "name": "Read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"file": {"type": "string"}}},
}}]
_IDLE = dict(active_decode_sessions=0, prefilling_sessions=0, pending_requests=0)


def _encode(text):
    # Atomic control tokens and a merge inside ordinary text, but not across a control token.
    tokens = []
    for i, part in enumerate(_SPECIAL.split(text)):
        if i % 2:
            tokens.append(0x80000000 | (crc32(part.encode()) & 0x7FFFFFFF))
        else:
            tokens.extend(256 if s == "ab" else ord(s) for s in re.findall("ab|[\\s\\S]", part))
    return tokens


def _full(messages, **config):
    return _encode(render_inkling2_prompt(messages, **config))


def _call(i=0, name="Read", arguments='{"file":"worker.py"}'):
    return {"id": f"call_{i}", "type": "function", "function": {
        "name": name, "arguments": arguments,
    }}


def _assistant(*calls, reasoning="Read before editing."):
    return {"role": "assistant", "content": None, "reasoning_content": reasoning,
            "tool_calls": list(calls)}


def _tool(i=0, content="ab", **fields):
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": content, **fields}


def _prepare(cache, prior=None, assistant=None, *, tenant="a", render=_full, **kwargs):
    prior = [_USER] if prior is None else prior
    assistant = _assistant(_call()) if assistant is None else assistant
    return cache.prepare_continuation_seed(
        tenant, prior, assistant, render_and_encode_fn=render, **kwargs,
    )


def _assemble(cache, prefix, delta, *, tenant="a", encode_text=None, **config):
    incoming = [*prefix, *delta]

    def encode_suffix(messages):
        assert list(messages) == delta
        names = {
            call["id"]: call["function"]["name"]
            for m in incoming if m.get("role") == "assistant"
            for call in m.get("tool_calls", ()) if call.get("id")
        }
        contextual_delta = [
            {**m, "name": m.get("name") or names.get(m.get("tool_call_id", ""), "")}
            if m.get("role") == "tool" else m
            for m in messages
        ]
        # The cached assistant prefix already contains the initial effort directive.
        rendered_delta = render_inkling2_prompt(
            contextual_delta, reasoning_effort=config.get("reasoning_effort"),
        )
        effort = _format_thinking_effort(config.get("reasoning_effort"))
        return _encode(rendered_delta.replace(effort, "", 1))

    return cache.try_fast_assemble_next_turn(
        tenant, incoming, encode_suffix_fn=encode_suffix, encode_text_fn=encode_text, **config,
    )


@pytest.mark.parametrize(
    "delta",
    [
        [_tool(content="ab" * 520 + "<|end_message|> ab")],
        [_tool(2, "ab third"), _tool(0, "ab first"), _tool(1, "ab second")],
        [_tool(), {"role": "user", "content": "ab next"}],
        [{"role": "user", "content": "ab, skip the tool"}],
        [_tool(name="ReadOverride", content="ab" * 520)],
        [_tool(content=[{"type": "text", "text": "ab one"}, {"type": "image"}])],
        [_tool(content=None)],
        [_tool(content="")],
    ],
    ids=["single-tool", "parallel-tools-out-of-order", "tool-and-user", "user-only",
         "explicit-tool-name", "multipart-tool", "missing-body", "empty-body"],
)
def test_assembly_matches_full_encoding(delta):
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    assistant = _assistant(_call(), _call(1, "Grep"), _call(2, "Bash"))
    config = {"tools": _TOOLS, "reasoning_effort": "medium"}
    seed = _prepare(cache, assistant=assistant, **config)
    prefix = [_USER, assistant]

    assert seed.prefix_tokens == tuple(_full(prefix, **config))
    assert seed.expected_tool_call_ids == ("call_0", "call_1", "call_2")
    assert seed.base_turn_messages_count == 2
    assert _assemble(cache, prefix, delta, encode_text=_encode, **config) == (
        _full([*prefix, *delta], **config), seed,
    )


@pytest.mark.parametrize("change", ["tenant", "tools", "effort", "transcript", "call-id", "argument-order"])
def test_changed_prefix_cannot_reuse_tokens(change):
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    assistant = _assistant(_call(arguments='{"b":1,"a":2}'))
    _prepare(cache, assistant=assistant, tools=_TOOLS, reasoning_effort="low")
    prefix = [_USER, assistant]
    kwargs = {"tools": _TOOLS, "reasoning_effort": "low", "tenant": "a"}
    if change == "tenant":
        kwargs["tenant"] = "b"
    elif change == "tools":
        kwargs["tools"] = [{**_TOOLS[0], "function": {**_TOOLS[0]["function"], "parameters": {}}}]
    elif change == "effort":
        kwargs["reasoning_effort"] = "high"
    elif change == "transcript":
        prefix = [{**_USER, "content": "another prompt"}, assistant]
    elif change == "call-id":
        prefix = [_USER, _assistant(_call(1, arguments='{"b":1,"a":2}'))]
    else:
        prefix = [_USER, _assistant(_call(arguments='{"a":2,"b":1}'))]
    assert _assemble(cache, prefix, [_tool()], **kwargs) is None
    assert cache.stats()["fast_assembly_misses"] == 1
    assert cache.stats()["seed_tokens_reused"] == 0


def test_openai_envelope_and_tool_schema_key_order_are_canonical():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    assistant = _assistant(_call())
    seed = _prepare(cache, assistant=assistant, tools=_TOOLS)
    reordered_tools = [{"function": dict(reversed(list(_TOOLS[0]["function"].items()))), "type": "function"}]
    messages = [dict(reversed(list(m.items()))) for m in [_USER, assistant]]
    assert _assemble(cache, messages, [_tool()], tools=reordered_tools) == (
        _full([*messages, _tool()], tools=reordered_tools), seed,
    )


def test_existing_assistant_tokens_preserve_the_sampling_boundary_without_rendering():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    assistant = _assistant(_call())
    past = render_inkling2_prompt([_USER])
    completed = render_inkling2_prompt([_USER, assistant])
    seed = _prepare(cache, assistant=assistant, prior_prompt_tokens=_encode(past),
                    assistant_generated_tokens=_encode(completed[len(past):]),
                    render=lambda *a, **kw: pytest.fail("exact generated tokens must bypass rendering"))

    assert seed.prefix_tokens == tuple(_encode(completed))
    assert re.fullmatch("[a-f0-9]{64}", seed.seed_key)
    with pytest.raises(FrozenInstanceError):
        seed.prewarmed_in_kv = True


def test_longest_live_prefix_wins_without_encoding_earlier_results():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    first = _assistant(_call())
    _prepare(cache, assistant=first)
    prior = [_USER, first, _tool(content="ab" * 500)]
    second = _assistant(_call(1))
    seed = _prepare(cache, prior, second)
    assert _assemble(cache, [*prior, second], [_tool(1)]) == (
        _full([*prior, second, _tool(1)]), seed,
    )
    stats = cache.stats()
    assert stats["seeds_created"] == 2
    assert stats["fast_assembly_hits"] == 1
    assert stats["seed_tokens_reused"] == len(seed.prefix_tokens)


def test_no_reuse_without_an_appended_message():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    assistant = _assistant(_call())
    _prepare(cache, assistant=assistant)
    assert _assemble(cache, [_USER, assistant], []) is None


def test_later_call_cannot_retroactively_rename_a_tool_in_the_cached_prefix():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    prior = [_USER, _assistant(_call()), _tool()]
    assistant = _assistant(_call(1))
    _prepare(cache, prior, assistant)
    assert _assemble(cache, [*prior, assistant], [_assistant(_call(name="Grep"))]) is None


def test_expiry_removes_queued_and_cached_seeds_at_the_same_deadline():
    now = [100.0]
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3(seed_ttl_s=5, clock=lambda: now[0])
    assistant = _assistant(_call())
    seed = _prepare(cache, assistant=assistant)
    assert seed.created_at == 100.0
    now[0] = 105.0
    assert _assemble(cache, [_USER, assistant], [_tool()]) is None
    assert cache.pop_next_kv_prewarm(**_IDLE) is None
    cache.mark_seed_prewarmed(seed.seed_key)
    assert cache.stats()["kv_prewarms_completed"] == 0


def test_seed_lru_evicts_the_unread_seed_and_its_queue_candidate():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3(max_seeds=2)
    a, b, c = (_assistant(_call(i)) for i in range(3))
    seed_a = _prepare(cache, assistant=a)
    _prepare(cache, assistant=b)
    assert _assemble(cache, [_USER, a], [_tool()]) is not None
    seed_c = _prepare(cache, assistant=c)
    assert _assemble(cache, [_USER, b], [_tool(1)]) is None
    assert {cache.pop_next_kv_prewarm(**_IDLE).seed_key for _ in range(2)} == {
        seed_a.seed_key, seed_c.seed_key,
    }


@pytest.mark.parametrize("load", [
    {"active_decode_sessions": 2}, {"prefilling_sessions": 1},
    {"pending_requests": 1}, {"draining": True},
])
def test_prewarm_does_not_pop_under_load(load):
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    seed = _prepare(cache)
    state = {**_IDLE, **load}
    assert not cache.can_prewarm_now(**state)
    assert cache.pop_next_kv_prewarm(**state) is None
    assert cache.pop_next_kv_prewarm(**_IDLE) == seed


def test_prewarm_pops_longest_and_marks_completion_once():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    short = _prepare(cache)
    assistant = _assistant(_call(1), reasoning="ab" * 30)
    longest = _prepare(cache, assistant=assistant)

    assert cache.can_prewarm_now(**{**_IDLE, "active_decode_sessions": 1})
    assert cache.pop_next_kv_prewarm(**_IDLE) == longest
    cache.mark_seed_prewarmed(longest.seed_key)
    cache.mark_seed_prewarmed(longest.seed_key)
    assert cache.stats()["kv_prewarms_completed"] == 1
    assert _assemble(cache, [_USER, assistant], [_tool(1)])[1].prewarmed_in_kv
    assert cache.pop_next_kv_prewarm(**_IDLE) == short
    assert cache.pop_next_kv_prewarm(**_IDLE) is None


def test_queue_capacity_keeps_longest_and_does_not_queue_plain_assistant():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3(max_prewarm_queue=1)
    longest = _prepare(cache, assistant=_assistant(_call(), reasoning="ab" * 30))
    _prepare(cache, assistant=_assistant(_call(1)))
    _prepare(cache, assistant=_assistant(reasoning="ab" * 100))
    assert cache.pop_next_kv_prewarm(**_IDLE) == longest
    assert cache.pop_next_kv_prewarm(**_IDLE) is None


def test_sibling_sessions_share_body_encoding_but_other_tenants_do_not():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3()
    body = "ab" * 5_000
    assistant = _assistant(_call())
    body_encodes = []

    def encode_text(text):
        if text == body:
            body_encodes.append(text)
        return _encode(text)

    for i, tenant in enumerate(["a"] * 4 + ["b"]):
        prior = [{"role": "user", "content": f"Request {i}"}]
        _prepare(cache, prior, assistant, tenant=tenant)
        result, _ = _assemble(cache, [*prior, assistant], [_tool(content=body)],
                              tenant=tenant, encode_text=encode_text)
        assert result == _full([*prior, assistant, _tool(content=body)])
        if i == 3:
            assert len(body_encodes) == 1
    assert len(body_encodes) == 2
    memo_stats = cache.stats()["tool_memo"]
    assert memo_stats["hits"] == 3
    assert memo_stats["misses"] == 2
    assert memo_stats["tokens_saved"] == 3 * len(_encode(body))


def test_short_bodies_bypass_and_threshold_length_is_cached():
    memo = prefetch.ToolResultTokenMemoV3(min_memo_chars=3)
    expected = [(1,), (2,), (3,), (3,)]
    encoder = iter([1, 2, 3])
    assert [memo.encode_tool_body("a", s, lambda _: [next(encoder)])
            for s in ("ab", "ab", "abc", "abc")] == expected
    assert memo.stats()["hits"] == memo.stats()["misses"] == 1


@pytest.mark.parametrize("capacity", [{"max_token_budget": 4}, {"max_entries": 2}])
def test_memo_evicts_least_recently_used_to_meet_each_budget(capacity):
    memo = prefetch.ToolResultTokenMemoV3(min_memo_chars=1, **capacity)
    encoded = []

    def encode(text):
        encoded.append(text)
        return _encode(text)

    for body in ("aa", "cc", "aa", "dd", "aa", "cc"):
        assert memo.encode_tool_body("a", body, encode) == tuple(_encode(body))
    assert encoded == ["aa", "cc", "dd", "cc"]
    assert memo.stats()["evictions"] == 2


def test_over_budget_body_does_not_evict_hot_entries():
    memo = prefetch.ToolResultTokenMemoV3(min_memo_chars=1, max_token_budget=2)
    assert memo.encode_tool_body("a", "a", _encode) == (97,)
    assert memo.encode_tool_body("a", "zzzz", _encode) == (122,) * 4
    assert memo.encode_tool_body("a", "a", lambda _: pytest.fail("evicted hot body")) == (97,)


def test_failed_encode_does_not_poison_the_memo():
    memo = prefetch.ToolResultTokenMemoV3(min_memo_chars=1)

    def fail(_):
        raise ValueError("tokenizer rejected input")

    with pytest.raises(ValueError, match="rejected input"):
        memo.encode_tool_body("a", "a", fail)
    assert memo.encode_tool_body("a", "a", _encode) == (97,)


def test_concurrent_unrelated_misses_do_not_block_each_others_encoders():
    memo = prefetch.ToolResultTokenMemoV3(min_memo_chars=1)
    encoders = threading.Barrier(2)

    def encode(text):
        encoders.wait(timeout=5)
        return _encode(text)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(memo.encode_tool_body, tenant, "ab", encode) for tenant in ("a", "b")]
        assert [job.result() for job in jobs] == [(256,), (256,)]


def test_16_thread_stress_keeps_work_isolated_and_deduplicates_cold_misses():
    cache = prefetch.SpeculativeTurnPrefetchCoordinatorV3(max_seeds=16)
    ready = threading.Barrier(16)
    encodes = []
    lock = threading.Lock()
    body = "ab" * 5_000

    def run(i):
        tenant = str(i % 4)
        prior = [{"role": "user", "content": f"request {i}"}]
        assistant = _assistant(_call(i))
        prefix = [*prior, assistant]
        delta = [_tool(i, body)]
        seed = _prepare(cache, prior, assistant, tenant=tenant)
        assert _assemble(cache, prefix, delta, tenant="wrong") is None
        ready.wait(timeout=10)

        def encode_text(text):
            if text == body:
                with lock:
                    encodes.append(tenant)
                # Let contenders reach the cold key while this encoder is active.
                threading.Event().wait(0.02)
            return _encode(text)

        assert _assemble(cache, prefix, delta, tenant=tenant, encode_text=encode_text) == (
            _full([*prefix, *delta]), seed,
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(run, range(16)))
    assert sorted(encodes) == ["0", "1", "2", "3"]
    stats = cache.stats()
    assert stats["fast_assembly_hits"] == stats["fast_assembly_misses"] == 16
    assert stats["tool_memo"]["hits"] == 12
    assert stats["tool_memo"]["misses"] == 4


def test_compiles_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython")
    pytest.importorskip("setuptools")
    from Cython.Build import cythonize
    from setuptools import Distribution, Extension

    source = tmp_path / Path(prefetch.__file__).name
    shutil.copyfile(prefetch.__file__, source)
    module_name = "_speculative_tool_prefetch_compile_test"
    extensions = cythonize(
        [Extension(module_name, [str(source)])],
        compiler_directives={"language_level": "3", "annotation_typing": False,
                             "binding": True, "embedsignature": False},
        nthreads=1,
        quiet=True,
    )
    dist = Distribution({"ext_modules": extensions})
    build = dist.get_command_obj("build_ext")
    build.build_lib = str(tmp_path)
    build.build_temp = str(tmp_path / "objects")
    build.ensure_finalized()
    build.run()
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, build.get_ext_fullpath(module_name))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        assert module.ToolResultTokenMemoV3(min_memo_chars=1).encode_tool_body("a", "ab", _encode) == (256,)
    finally:
        sys.modules.pop(module_name)
