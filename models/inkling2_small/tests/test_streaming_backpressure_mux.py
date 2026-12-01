"""Exercise the stream contract without loading the model or starting a server."""

import asyncio
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from queue import Empty

import pytest

from models.inkling2_small.serving import streaming_backpressure_mux as mux


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def tool_delta(index, arguments, **identity):
    return {"index": index, "function": {"arguments": arguments}, **identity}


def test_merge_preserves_text_tool_identity_and_arguments_in_arrival_order():
    older = {
        "reasoning": "think ",
        "content": "reply ",
        "tool_call_deltas": [
            {"index": 2, "id": "call_b", "type": "function",
             "function": {"name": "search", "arguments": '{"q":'}},
            tool_delta(0, '{"path":', id="call_a"),
        ],
        "tool_calls": [{"id": "complete_a"}],
    }
    newer = {
        "reasoning": "again",
        "content": "now",
        "tool_call_deltas": [
            tool_delta(0, '"a"}'),
            tool_delta(2, '"b"'),
            tool_delta(2, "}"),
            tool_delta(3, "{}", id="call_c"),
        ],
        "tool_calls": [{"id": "complete_b"}],
    }
    snapshots = deepcopy((older, newer))

    assert mux.merge_stream_delta_dicts(older, newer) == {
        "reasoning": "think again",
        "content": "reply now",
        "tool_call_deltas": [
            {"index": 2, "id": "call_b", "type": "function",
             "function": {"name": "search", "arguments": '{"q":"b"}'}},
            tool_delta(0, '{"path":"a"}', id="call_a"),
            tool_delta(3, "{}", id="call_c"),
        ],
        "tool_calls": [{"id": "complete_a"}, {"id": "complete_b"}],
    }
    assert (older, newer) == snapshots


@pytest.mark.parametrize("terminal", [{"done": True}, {"error": ""}])
def test_terminal_delta_cannot_be_merged_in_either_direction(terminal):
    with pytest.raises(ValueError):
        mux.merge_stream_delta_dicts({"content": "token"}, terminal)
    with pytest.raises(ValueError):
        mux.merge_stream_delta_dicts(terminal, {"content": "token"})


@pytest.mark.parametrize("first", [
    {"content": "text"},
    {"reasoning": "thinking"},
    {"tool_call_deltas": [tool_delta(0, "", id="first_tool")]},
])
def test_first_meaningful_chunk_is_immediate_even_with_a_backlog(first):
    clock = Clock()
    c = mux.AdaptiveSSETokenCoalescerV3(clock=clock)
    assert c.push({"content": ""}) == [{"content": ""}]
    assert c.push(first, queue_depth=32) == [first]
    assert c.flush() is None


def test_no_backlog_means_no_coalescing_delay():
    c = mux.AdaptiveSSETokenCoalescerV3(clock=Clock())
    assert c.push({"content": "first"}) == [{"content": "first"}]
    assert c.push({"content": "next"}) == [{"content": "next"}]


def test_backlog_window_scales_and_starts_at_the_first_buffered_delta():
    clock = Clock()
    c = mux.AdaptiveSSETokenCoalescerV3(clock=clock, immediate_first_chunk=False)
    assert c.push({"content": "a"}, queue_depth=30) == []
    clock.now = 0.003
    assert c.push({"content": "b"}, queue_depth=30) == []
    clock.now = 0.008
    assert c.push({"content": "c"}, queue_depth=30) == [{"content": "abc"}]
    assert c.push({"content": "d"}, queue_depth=1) == []
    clock.now = 0.011
    assert c.push({"content": "e"}, queue_depth=1) == [{"content": "de"}]


def test_character_limit_counts_reasoning_and_partial_tool_arguments():
    c = mux.AdaptiveSSETokenCoalescerV3(
        clock=Clock(), immediate_first_chunk=False, flush_char_threshold=4,
    )
    assert c.push({"reasoning": "ab"}, queue_depth=8) == []
    assert c.push({"reasoning": "cd"}, queue_depth=8) == [{"reasoning": "abcd"}]
    assert c.push({"tool_call_deltas": [tool_delta(0, "ab")]}, queue_depth=8) == []
    assert c.push({"tool_call_deltas": [tool_delta(0, "cd")]}, queue_depth=8) == [
        {"tool_call_deltas": [tool_delta(0, "abcd")]},
    ]


def test_newline_and_completed_tool_block_flush_without_waiting():
    c = mux.AdaptiveSSETokenCoalescerV3(clock=Clock(), immediate_first_chunk=False)
    assert c.push({"content": "line", "tool_calls": []}, queue_depth=8) == []
    assert c.push({"content": "\n"}, queue_depth=8) == [
        {"content": "line\n", "tool_calls": []},
    ]
    assert c.push({"tool_call_deltas": [tool_delta(0, "{}")]}, queue_depth=8) == []
    completed = {"tool_calls": [{"index": 0}], "tool_call_deltas": []}
    assert c.push(completed, queue_depth=8) == [
        {**completed, "tool_call_deltas": [tool_delta(0, "{}")]},
    ]
    c = mux.AdaptiveSSETokenCoalescerV3(
        clock=Clock(), immediate_first_chunk=False, flush_on_newline=False,
    )
    assert c.push({"content": "\n"}, queue_depth=8) == []
    assert c.flush() == {"content": "\n"}
    assert c.flush() is None


@pytest.mark.parametrize("terminal", [{"done": True, "completion_tokens": 17}, {"error": None}])
def test_coalescer_flushes_pending_delta_before_terminal(terminal):
    c = mux.AdaptiveSSETokenCoalescerV3(clock=Clock(), immediate_first_chunk=False)
    assert c.push({"content": "last"}, queue_depth=8) == []
    assert c.push(terminal, queue_depth=8) == [{"content": "last"}, terminal]
    assert c.flush() is None
    assert c.push(terminal, queue_depth=8) == [terminal]


def test_coalescer_keeps_stream_block_transitions_in_order():
    c = mux.AdaptiveSSETokenCoalescerV3(clock=Clock(), immediate_first_chunk=False)
    tool = {"tool_call_deltas": [tool_delta(0, "{}", id="call_0")]}
    assert c.push(tool, queue_depth=8) == []
    assert c.push({"content": "after the tool"}, queue_depth=8) == [tool]
    assert c.flush() == {"content": "after the tool"}


def drain(stream):
    items = []
    while True:
        try:
            items.append(stream.get_nowait())
        except Empty:
            return items


def test_compaction_is_lossless_when_producer_outpaces_consumer():
    rng = random.Random(0)
    stream = mux.BoundedBackpressureStreamV3(max_buffered_items=4)
    pieces = [rng.choice(["a", "β", "🫐", "", "\n", "xyz"]) for _ in range(400)]
    for piece in pieces:
        stream.put_nowait({"content": piece})
    done = {"done": True, "completion_tokens": len(pieces)}
    stream.put_nowait(done)
    stream.put_nowait(None)

    buffered = stream.stats()
    assert buffered.buffered_bytes > 0
    assert buffered.high_watermark_events > 0
    assert buffered.hard_stall_aborts == 0
    result = drain(stream)
    assert len(result) <= 4
    assert "".join(item["content"] for item in result[:-2]) == "".join(pieces)
    assert result[-2:] == [done, None]
    stats = stream.stats()
    assert stats.buffered_bytes == 0
    assert stats.pushed_items == len(pieces) + 2
    assert stats.emitted_batches == len(result) - 1
    assert stats.in_place_compactions == stats.coalesced_deltas == len(pieces) + 2 - len(result)
    assert buffered.emitted_batches == 0


def test_compaction_does_not_cross_terminal_or_reorder_stream_blocks():
    stream = mux.BoundedBackpressureStreamV3(max_buffered_items=2)
    error = {"error": "producer failure"}
    tool = {"tool_call_deltas": [tool_delta(0, "{}", id="call_0")]}
    for item in ({"content": "before"}, tool, {"content": "after"}, error, None):
        stream.put_nowait(item)
    assert drain(stream) == [{"content": "before", **tool}, {"content": "after"}, error, None]


def test_byte_pressure_compacts_even_below_item_limit():
    stream = mux.BoundedBackpressureStreamV3(high_watermark_bytes=100)
    stream.put_nowait({"content": "α" * 40})
    stream.put_nowait({"content": "β" * 40})
    assert stream.stats().in_place_compactions == 1
    assert drain(stream) == [{"content": "α" * 40 + "β" * 40}]


@pytest.mark.parametrize("producer_detects", [False, True])
def test_sustained_byte_pressure_aborts_once_after_timeout(producer_detects):
    clock = Clock()
    stream = mux.BoundedBackpressureStreamV3(
        high_watermark_bytes=64, hard_stall_timeout_s=10, clock=clock,
    )
    clock.now = 100
    stream.put_nowait({"content": "β" * 50})
    clock.now = 109
    stream.put_nowait({"content": "preserve until timeout"})
    assert stream.stats().hard_stall_aborts == 0
    clock.now = 110
    if producer_detects:
        stream.put_nowait({"content": "late"})
    assert stream.get_nowait() == {"error": "Client stream stalled beyond hard_stall_timeout_s"}
    stream.put_nowait({"content": "even later"})
    assert drain(stream) == [None]
    assert stream.stats().hard_stall_aborts == 1
    assert stream.stats().buffered_bytes == 0


def test_successful_drain_resets_timeout_even_if_pressure_remains():
    clock = Clock()
    stream = mux.BoundedBackpressureStreamV3(
        high_watermark_bytes=100, hard_stall_timeout_s=10, clock=clock,
    )
    tool = {"tool_call_deltas": [tool_delta(0, "x" * 200)]}
    stream.put_nowait(tool)
    stream.put_nowait({"content": "a" * 200})
    clock.now = 9
    assert stream.get_nowait() == tool
    assert stream.stats().buffered_bytes > 100
    clock.now = 18
    stream.put_nowait(None)
    assert drain(stream) == [{"content": "a" * 200}, None]
    assert stream.stats().hard_stall_aborts == 0


def test_async_get_receives_threaded_puts_and_sync_get_shares_the_fifo():
    async def consume():
        stream = mux.BoundedBackpressureStreamV3()
        stream.put_nowait({"content": "sync"})
        assert stream.get_nowait() == {"content": "sync"}
        waiting = asyncio.create_task(stream.aget())
        await asyncio.sleep(0)
        assert not waiting.done()

        def produce():
            stream.put_nowait({"reasoning": "thread"})
            stream.put_nowait({"content": "next"})
            stream.put_nowait(None)

        await asyncio.to_thread(produce)
        assert await asyncio.wait_for(waiting, 2) == {"reasoning": "thread"}
        assert stream.get_nowait() == {"content": "next"}
        assert await stream.aget() is None

    asyncio.run(consume())


def test_cancelled_async_wait_does_not_consume_a_delta():
    async def consume():
        stream = mux.BoundedBackpressureStreamV3()
        cancelled = asyncio.create_task(stream.aget())
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        await asyncio.to_thread(stream.put_nowait, {"content": "keep"})
        assert await asyncio.wait_for(stream.aget(), 2) == {"content": "keep"}

    asyncio.run(consume())


def test_cython_translates_streaming_backpressure_mux(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "streaming_backpressure_mux.c"
    result = subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(mux.__file__))],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Cython {cython.__version__}:\n{result.stderr}"
    assert output.stat().st_size > 0
