"""Exercise adaptive SSE cadence without network or real timers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from threading import Barrier

import pytest

from models.inkling2_small.serving import adaptive_sse_frame_coalescer as sse


class Clock:
    now = 0.0
    reads = 0

    def __call__(self):
        self.reads += 1
        return self.now


def busy(clock, **kwargs):
    policy = sse.AdaptiveSSECoalescerPolicyV3(
        low_concurrency_streams=1, high_concurrency_streams=2, clock=clock, **kwargs,
    )
    return policy, policy.open_stream(), policy.open_stream()


def test_window_interpolates_and_low_concurrency_always_flushes():
    policy = sse.AdaptiveSSECoalescerPolicyV3(clock=Clock())
    assert [policy.target_window_ms(n) for n in (0, 4, 9, 14, 19, 24, 32)] == [
        0.0, 0.0, 3.0, 6.0, 9.0, 12.0, 12.0,
    ]
    stream = policy.open_stream()
    assert stream.push_delta(text="a").flush_reason == "first_token_ttft"
    assert stream.push_delta(text="b") == sse.CoalescedSSEFlushV3(
        "b", "", 1, 0.0, "unthrottled_low_concurrency",
    )


def test_high_concurrency_first_meaningful_delta_does_not_even_read_clock():
    clock = Clock()
    policy, stream, other = busy(clock, max_buffered_chars=1, max_buffered_chunks=1)
    assert stream.push_delta() is None
    assert stream.flush_immediate() is None
    assert stream.push_delta(reasoning="first\n") == sse.CoalescedSSEFlushV3(
        "", "first\n", 1, 0.0, "first_token_ttft",
    )
    assert other.push_delta(text="another first").held_ms == 0.0
    assert clock.reads == 0
    assert policy.stats()["ttft_immediate_flushes"] == 2
    assert policy.stats()["raw_chunks_in"] == 2


def test_timer_flushes_from_first_buffered_chunk_not_last_chunk():
    clock = Clock()
    policy, stream, _ = busy(clock)
    stream.push_delta(text="initial")
    assert stream.push_delta(text="one") is None
    clock.now = 0.005
    assert stream.push_delta(text="two") is None
    clock.now = 0.0119
    assert stream.flush_if_due() is None
    clock.now = 0.012
    frame = stream.flush_if_due()
    assert frame == sse.CoalescedSSEFlushV3("onetwo", "", 2, 12.0, "window_elapsed")
    assert stream.flush_if_due() is None
    assert policy.stats()["chunks_saved"] == 1


def test_due_push_includes_new_chunk_without_resetting_oldest_deadline():
    clock = Clock()
    _, stream, _ = busy(clock)
    stream.push_delta(text="initial")
    assert stream.push_delta(text="one") is None
    clock.now = 0.020
    frame = stream.push_delta(text="two")
    assert frame == sse.CoalescedSSEFlushV3("onetwo", "", 2, 20.0, "window_elapsed")


def test_concurrency_dropping_to_low_flushes_on_next_tick():
    clock = Clock()
    policy, stream, other = busy(clock)
    stream.push_delta(text="initial")
    assert stream.push_delta(text="one") is None
    other.close()
    clock.now = 0.001
    frame = stream.flush_if_due()
    assert frame == sse.CoalescedSSEFlushV3(
        "one", "", 1, 1.0, "unthrottled_low_concurrency",
    )
    assert policy.stats()["active_streams"] == 1


def test_channel_switch_flushes_reasoning_before_first_text_without_waiting():
    clock = Clock()
    _, stream, _ = busy(clock)
    assert stream.push_delta(reasoning="initial ").flush_reason == "first_token_ttft"
    assert stream.push_delta(reasoning="buffered") is None
    clock.now = 0.002
    assert stream.push_delta(reasoning=" thought", text="answer") == sse.CoalescedSSEFlushV3(
        "answer", "buffered thought", 2, 2.0, "channel_switch",
    )
    assert stream.flush_immediate() is None


def test_reverse_channel_switch_never_reorders_existing_text():
    clock = Clock()
    _, stream, _ = busy(clock)
    stream.push_delta(text="initial")
    assert stream.push_delta(text="old text") is None
    frame = stream.push_delta(reasoning="new thought", text="new text")
    assert frame == sse.CoalescedSSEFlushV3("old text", "", 1, 0.0, "channel_switch")
    assert stream.flush_if_due() == sse.CoalescedSSEFlushV3(
        "new text", "new thought", 1, 0.0, "channel_switch",
    )


@pytest.mark.parametrize(
    ("options", "chunks", "reason"),
    [
        ({"max_buffered_chunks": 2}, [{"text": "a"}, {"text": "b"}], "chunk_cap"),
        ({"max_buffered_chars": 3}, [{"text": "á"}, {"text": "🦊"}], "char_cap"),
        ({}, [{"text": "a"}, {"text": "b\n"}], "newline_boundary"),
        ({}, [{"reasoning": "a"}, {"reasoning": "b\n"}], "newline_boundary"),
    ],
)
def test_chunk_character_and_newline_boundaries_flush_immediately(options, chunks, reason):
    _, stream, _ = busy(Clock(), **options)
    stream.push_delta(text="initial")
    for delta in chunks[:-1]:
        assert stream.push_delta(**delta) is None
    frame = stream.push_delta(**chunks[-1])
    assert frame.flush_reason == reason and frame.held_ms == 0.0
    assert frame.raw_chunks_merged == len(chunks)
    assert frame.text_delta == "".join(delta.get("text", "") for delta in chunks)
    assert frame.reasoning_delta == "".join(delta.get("reasoning", "") for delta in chunks)


def test_tool_and_terminal_boundaries_flush_pending_data_without_a_timer():
    clock = Clock()
    policy, stream, peer = busy(clock, flush_on_newline=False)
    stream.push_delta(text="initial")
    assert stream.push_delta(text="a\n") is None
    clock.now = 0.001
    tool = stream.flush_immediate()
    assert tool == sse.CoalescedSSEFlushV3("a\n", "", 1, 1.0, "terminal_or_tool_boundary")
    assert stream.push_delta(text="b") is None
    assert stream.flush_immediate("done").flush_reason == "done"
    stream.close()
    stream.close()
    assert stream.flush_if_due() is None and stream.flush_immediate() is None
    with pytest.raises(RuntimeError, match="closed"):
        stream.push_delta(text="late")
    peer.close()
    assert policy.stats() == {
        "active_streams": 0, "total_streams": 2, "raw_chunks_in": 3,
        "frames_flushed": 3, "chunks_saved": 0, "ttft_immediate_flushes": 1,
    }


def test_concurrent_stream_lifecycle_preserves_all_counts():
    count = 12
    policy = sse.AdaptiveSSECoalescerPolicyV3(
        low_concurrency_streams=1, high_concurrency_streams=8, clock=lambda: 0.0,
    )
    opened, buffered = Barrier(count), Barrier(count)

    def run(i):
        stream = policy.open_stream()
        try:
            opened.wait(timeout=5.0)
            assert policy.stats()["active_streams"] == count
            assert stream.push_delta(text=str(i)).flush_reason == "first_token_ttft"
            assert stream.push_delta(text="a") is None and stream.push_delta(text="b") is None
            buffered.wait(timeout=5.0)
            assert stream.flush_immediate().text_delta == "ab"
        finally:
            stream.close()
            stream.close()

    with ThreadPoolExecutor(max_workers=count) as pool:
        list(pool.map(run, range(count)))
    assert policy.stats() == {
        "active_streams": 0, "total_streams": count, "raw_chunks_in": count * 3,
        "frames_flushed": count * 2, "chunks_saved": count, "ttft_immediate_flushes": count,
    }


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    source = Path(sse.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "adaptive_sse_frame_coalescer.c"
    subprocess.run([
        sys.executable, "-m", "cython", "-3", "-X",
        "annotation_typing=False,binding=True,embedsignature=False", "-o", str(output), str(source),
    ], check=True)
    assert output.stat().st_size > 0
