"""Exercise the loop breaker at the public OpenAI and Anthropic message boundaries."""

import copy
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

from models.inkling2_small.serving import agent_loop_circuit_breaker as breaker


def _openai(name, args="{}", result="unchanged", *, turn=0, error=False):
    call_id = f"call-{turn}"
    call = {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}},
    ]}
    if result is None:
        return [call]
    return [call, {"role": "tool", "tool_call_id": call_id, "content": result, "is_error": error}]


def _anthropic(name, args, result, *, turn=0, error=False):
    call_id = f"use-{turn}"
    return [
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "never fingerprint reasoning"},
            {"type": "tool_use", "id": call_id, "name": name, "input": args},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": result, "is_error": error},
        ]},
    ]


def _history(names, *, result="unchanged"):
    return [msg for turn, name in enumerate(names) for msg in _openai(name, result=result, turn=turn)]


def test_fingerprints_are_keyed_canonical_and_never_retain_private_arguments_or_results():
    name, filename, contents = "private-tool-name", "private-secret-path", "private-file-contents"
    messages = _openai(name, '{"z":2,"a":{"path":"private-secret-path","x":1}}', contents)
    messages += _anthropic(name, {"a": {"x": 1, "path": filename}, "z": 2}, contents, turn=1)
    baseline = breaker.extract_tool_turn_fingerprints(messages, digest_salt=b"one")
    assert len(baseline) == 2 and baseline[0] == baseline[1]
    fp = baseline[0]
    assert fp.tool_count == 1
    assert re.fullmatch("[0-9a-f]{16}", fp.call_signature_hex)
    assert re.fullmatch("[0-9a-f]{16}", fp.result_signature_hex)
    assert baseline == breaker.extract_tool_turn_fingerprints(messages, digest_salt=b"one")
    changed = breaker.extract_tool_turn_fingerprints(messages, digest_salt=b"two")
    assert changed[0].call_signature_hex != fp.call_signature_hex
    assert changed[0].result_signature_hex != fp.result_signature_hex
    assert all(private not in repr(baseline) for private in (name, filename, contents))


def test_malformed_json_is_stripped_and_different_calls_stay_distinct():
    messages = _openai("tool", "  {invalid   ", turn=0) + _openai("tool", "{invalid", turn=1)
    messages += _openai("tool", "{invalid2", turn=2) + _openai("other", "{invalid", turn=3)
    a, b, c, d = breaker.extract_tool_turn_fingerprints(messages)
    assert a == b
    assert len({a.call_signature_hex, c.call_signature_hex, d.call_signature_hex}) == 3


def test_parallel_results_match_calls_by_id_and_pending_batches_have_no_result_hash():
    call = {"role": "assistant", "tool_calls": [
        {"id": "a", "function": {"name": "read", "arguments": '{"path":"x"}'}},
        {"id": "b", "function": {"name": "read", "arguments": '{"path":"y"}'}},
    ]}
    result_a = {"role": "tool", "tool_call_id": "a", "content": "first"}
    result_b = {"role": "tool", "tool_call_id": "b", "content": "second"}
    orphan = {"role": "tool", "tool_call_id": "unknown", "content": "unrelated result"}
    pending, = breaker.extract_tool_turn_fingerprints([call, result_a, orphan])
    ready, = breaker.extract_tool_turn_fingerprints([call, result_b, result_a])
    assert ready == breaker.extract_tool_turn_fingerprints([call, result_a, result_b, orphan])[0]
    assert pending.call_signature_hex == ready.call_signature_hex
    assert pending.tool_count == ready.tool_count == 2
    assert pending.result_signature_hex == ""
    swapped_result, = breaker.extract_tool_turn_fingerprints([call, {**result_b, "content": "first"}, result_a])
    assert swapped_result.result_signature_hex != ready.result_signature_hex


@pytest.mark.parametrize("names,period,repeats,action", [
    ("", 0, 0, "allow"),
    ("A", 0, 0, "allow"),
    ("AA", 1, 2, "allow"),
    ("AAA", 1, 3, "inject_loop_warning"),
    ("AAAAAA", 1, 6, "reject_runaway_loop"),
    ("ABABAB", 2, 3, "inject_loop_warning"),
    ("ABCABCABC", 3, 3, "inject_loop_warning"),
    ("ABCDABCDABCD", 4, 3, "inject_loop_warning"),
    ("ABBABBABBABBABBABB", 3, 6, "reject_runaway_loop"),
    ("XYABABABABABAB", 2, 6, "reject_runaway_loop"),
    ("ABCDECDEABCDEF", 0, 0, "allow"),
    ("AAAAB", 0, 0, "allow"),
])
def test_detects_the_strongest_exact_trailing_cycle(names, period, repeats, action):
    verdict = breaker.AgentToolLoopBreakerV3().evaluate_messages(_history(names))
    assert (verdict.detected_period, verdict.repeat_count, verdict.action) == (period, repeats, action)
    assert bool(verdict.warning_nudge) == (action == "inject_loop_warning")


@pytest.mark.parametrize("human", [
    {"role": "user", "content": "Please rerun the same command."},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "use-5", "content": "retried"},
        {"type": "text", "text": "Please rerun the same command."},
    ]},
    {"role": "user", "content": [{"type": "image", "source": {"data": "private"}}]},
])
def test_human_input_resets_history_but_tool_results_do_not(human):
    history = [
        msg for index in range(6)
        for msg in _anthropic("read", {}, "unchanged", turn=index)
    ]
    loop = breaker.AgentToolLoopBreakerV3()
    assert loop.evaluate_messages(history).action == "reject_runaway_loop"
    assert loop.evaluate_messages([*history, human]).action == "allow"
    continued = [*history, human, *_anthropic("read", {}, "unchanged", turn=7)]
    assert len(breaker.extract_tool_turn_fingerprints(continued)) == 1
    assert loop.evaluate_messages(continued).action == "allow"


def test_identical_explicit_errors_can_trip_breaker_even_when_call_arguments_change():
    loop = breaker.AgentToolLoopBreakerV3()

    def history(failed, count):
        return [
            msg for index in range(count)
            for msg in _anthropic("tool", {"index": index}, "same error content", turn=index, error=failed)
        ]

    success = loop.evaluate_messages(history(False, 6))
    assert success.action == "allow" and success.identical_result_streak == 6
    warning = loop.evaluate_messages(history(True, 3))
    rejected = loop.evaluate_messages(history(True, 6))
    assert warning.action == "inject_loop_warning" and warning.identical_result_streak == 3
    assert rejected.action == "reject_runaway_loop" and rejected.identical_result_streak == 6
    assert rejected.detected_period == 0
    assert "same error content" not in json.dumps(asdict(rejected))


def test_changing_results_do_not_hide_call_cycles_but_do_break_the_result_streak():
    messages = [
        msg for index in range(6)
        for msg in _openai("same", result=str(index), turn=index)
    ]
    loop = breaker.AgentToolLoopBreakerV3()
    verdict = loop.evaluate_messages(messages)
    assert verdict.action == "reject_runaway_loop" and verdict.repeat_count == 6
    assert verdict.identical_result_streak == 1
    pending = loop.evaluate_messages([*messages, *_openai("same", result=None, turn=7)])
    assert pending.identical_result_streak == 0


def test_warning_appends_only_at_tail_and_does_not_mask_later_rejection():
    messages = _history("AAA")
    original = copy.deepcopy(messages)
    loop = breaker.AgentToolLoopBreakerV3()
    verdict = loop.evaluate_messages(messages)
    assert loop.stats()["warnings_injected"] == 0
    warned = loop.apply_warning_if_needed(messages, verdict)
    assert messages == original == warned[:-1]
    assert warned[-1]["role"] in {"system", "developer"}
    assert warned[-1]["content"] == verdict.warning_nudge
    assert loop.apply_warning_if_needed(warned, verdict) == warned
    assert loop.stats()["warnings_injected"] == 1

    more = [*warned, *_history("AAA")]
    verdict = loop.evaluate_messages(more)
    assert verdict.action == "reject_runaway_loop"
    assert loop.apply_warning_if_needed(more, verdict) == more


def test_counters_are_thread_safe_and_detached_from_the_returned_histogram():
    loop = breaker.AgentToolLoopBreakerV3(warn_repeat_threshold=2, reject_repeat_threshold=3, max_cycle_period=2)

    def process(names):
        messages = _history(names)
        verdict = loop.evaluate_messages(messages)
        loop.apply_warning_if_needed(messages, verdict)
        return verdict.action

    with ThreadPoolExecutor(max_workers=8) as pool:
        actions = list(pool.map(process, ["ABAB", "AAA", "ABCABC"] * 30))
    assert actions.count("inject_loop_warning") == actions.count("reject_runaway_loop") == actions.count("allow") == 30
    stats = loop.stats()
    assert stats["evaluated_total"] == 90
    assert stats["warnings_injected"] == stats["loops_rejected"] == 30
    assert stats["period_histogram"] == {1: 30, 2: 30}
    stats["period_histogram"].clear()
    assert loop.stats()["period_histogram"] == {1: 30, 2: 30}


def test_cython_translation_matches_the_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "agent_loop_circuit_breaker.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(breaker.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
