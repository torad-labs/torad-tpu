"""Stop sequences as the live off-thread detokenizer applies them to a request's stream.

Each case drives `Detokenizer.run()` (the loop the scheduler's detokenizer thread runs) with
packed token entries and reads what the client would receive from the request's out queue.
"""

import queue
from typing import Any, NamedTuple

import pytest

from torad_tpu.models.inkling2_small.chat import Inkling2StreamParser
from torad_tpu.scheduler.detokenizer import Detokenizer
from torad_tpu.scheduler.requests import (
    PackedDetokBatch,
    PackedDetokEntry,
    _ActiveDecode,
    _PendingRequest,
)
from torad_tpu.scheduler.stream import _AsyncOutQueue
from torad_tpu.scheduler.tokens import IncrementalTokenizerDecoder

EOS_ID = 10_000


class _PieceTokenizer:
    """Token id `i` decodes to `pieces[i]`."""

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._pieces[i] for i in ids)


class Streamed(NamedTuple):
    content: list[str]
    done: dict[str, Any]
    act: _ActiveDecode


def stream(pieces: list[str], stops: tuple[str, ...], *, eos: bool = False, finish_reason: str = "stop") -> Streamed:
    req = _PendingRequest(
        req_id="stop-case",
        prompt_tokens=[1],
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        stop_strings=stops,
        out_queue=_AsyncOutQueue(),
        loop=None,
    )
    act = _ActiveDecode(
        req=req,
        session_id="stop-case",
        next_input_token=0,
        decoder=IncrementalTokenizerDecoder(_PieceTokenizer(pieces), stop_ids=frozenset({EOS_ID})),
        parser=Inkling2StreamParser(),
    )
    token_ids = tuple(range(len(pieces))) + ((EOS_ID,) if eos else ())

    detok_queue: queue.SimpleQueue = queue.SimpleQueue()
    detok_queue.put(
        PackedDetokBatch(
            entries=(PackedDetokEntry(act=act, token_ids=token_ids, finalize=True, finish_reason=finish_reason),)
        )
    )
    detok_queue.put(None)
    Detokenizer(
        _detok_queue=detok_queue,
        _stop_token_ids=frozenset({EOS_ID}),
        _control_token_ids=frozenset(),
        _has_full_control_vocab=True,
    ).run()

    items = []
    while True:
        try:
            items.append(req.out_queue.get_nowait())
        except queue.Empty:
            break
    assert items[-1] is None
    done = [item for item in items if item and item.get("done")]
    assert len(done) == 1
    content = [item["content"] for item in items if item and not item.get("done") and item.get("content")]
    return Streamed(content, done[0], act)


@pytest.mark.parametrize("stops", [("END", "END_ALL"), ("END_ALL", "END")])
def test_longest_stop_wins_when_both_complete_in_one_decoded_piece(stops):
    out = stream(["before ", "END_ALL after"], stops)
    assert out.content == ["before "]
    assert out.done["finish_reason"] == "stop"
    assert out.done["stop_sequence"] == "END_ALL"
    assert out.done["completion_tokens"] == 2


@pytest.mark.parametrize("stops", [("END", "END_ALL"), ("END_ALL", "END")])
def test_complete_shorter_stop_ends_the_stream_without_waiting_for_a_longer_one(stops):
    out = stream(["x ", "EN", "D", "_ALL", " tail"], stops)
    assert out.content == ["x "]
    assert out.done["finish_reason"] == "stop"
    assert out.done["stop_sequence"] == "END"
    assert out.done["completion_tokens"] == 3


def test_partial_stop_is_withheld_then_released_when_it_turns_out_to_be_text():
    out = stream(["abc E", "ND", "_AL", "X"], ("END_ALL",))
    assert out.content == ["abc ", "END_ALX"]
    assert out.done["finish_reason"] == "stop"
    assert "stop_sequence" not in out.done


def test_withheld_partial_stop_is_released_on_eos_token():
    out = stream(["done END_A"], ("END_ALL",), eos=True)
    assert out.content == ["done ", "END_A"]
    assert out.done["finish_reason"] == "stop"
    assert "stop_sequence" not in out.done


def test_withheld_partial_stop_is_released_when_generation_ends_at_length():
    out = stream(["done END_A"], ("END_ALL",), finish_reason="length")
    assert out.content == ["done ", "END_A"]
    assert out.done["finish_reason"] == "length"
    assert "stop_sequence" not in out.done


def test_requests_without_stops_stream_unchanged_and_allocate_no_matcher():
    out = stream(["hello ", "wor", "ld"], ())
    assert out.content == ["hello ", "wor", "ld"]
    assert out.act._stop_matcher is None
