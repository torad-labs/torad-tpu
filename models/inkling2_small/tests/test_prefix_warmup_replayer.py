"""Exercise prefix replay through the serving scheduler's callback boundary."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from models.inkling2_small.serving import prefix_warmup_replayer as replay


class ReplaySlots:
    """In-memory stand-in for the engine's live sessions and pinned prefixes."""

    def __init__(self, cache_hits=None):
        self.cache_hits = cache_hits or {}
        self.live = {}
        self.opened = []
        self.chunks = []
        self.pinned = []
        self.aborted = []

    def open(self, session_id, token_ids):
        assert not self.live
        assert isinstance(token_ids, list)
        tokens = tuple(token_ids)
        pos = self.cache_hits.get(tokens, 0)
        self.live[session_id] = (tokens, pos)
        self.opened.append((session_id, tokens))
        return pos

    def advance(self, session_id, budget):
        tokens, pos = self.live[session_id]
        new_pos = min(pos + budget, len(tokens))
        self.chunks.append((pos, budget, new_pos))
        self.live[session_id] = (tokens, new_pos)
        return new_pos

    def finalize(self, session_id, name, token_ids):
        tokens, pos = self.live.pop(session_id)
        assert token_ids == tokens
        assert pos == len(tokens)
        self.pinned.append((name, token_ids))

    def abort(self, session_id):
        self.live.pop(session_id, None)
        self.aborted.append(session_id)

    def tick(self, scheduler, **kwargs):
        callbacks = dict(
            open_replay_fn=self.open,
            advance_chunk_fn=self.advance,
            finalize_pin_fn=self.finalize,
            abort_replay_fn=self.abort,
        )
        return scheduler.step_once(**(callbacks | kwargs))


@pytest.mark.parametrize(
    "condition",
    [
        {"active_decode_sessions": 1},
        {"prefilling_sessions": 1},
        {"pending_requests": 1},
        {"memory_pressure_state": "elevated"},
        {"draining": True},
    ],
)
def test_busy_scheduler_does_no_replay_and_releases_any_open_slot(condition):
    scheduler = replay.BackgroundPrefixPinReplayerV3(slice_tokens=2)
    slots = ReplaySlots()
    job = scheduler.enqueue("prefix", range(8))
    assert scheduler.can_step_now() == (True, "idle_ok")
    allowed, reason = scheduler.can_step_now(**condition)
    assert not allowed and reason != "idle_ok"

    gated = slots.tick(scheduler, **condition)
    assert not gated.ran and not gated.aborted_for_foreground
    assert gated.reason == reason
    assert not slots.opened

    assert slots.tick(scheduler).tokens_advanced == 2
    interrupted = slots.tick(scheduler, **condition)
    assert not interrupted.ran and interrupted.aborted_for_foreground
    assert (interrupted.job_id, interrupted.name) == (job.job_id, job.name)
    assert interrupted.tokens_advanced == 0
    assert not slots.live
    assert slots.aborted == [slots.opened[0][0]]
    assert len(slots.chunks) == 1
    assert scheduler.stats()["queued_jobs"] == 1
    assert scheduler.stats()["foreground_aborts"] == 1


def test_abort_restarts_from_cache_at_front_of_full_queue():
    scheduler = replay.BackgroundPrefixPinReplayerV3(slice_tokens=2, max_queued_jobs=2)
    slots = ReplaySlots({(1, 2, 3, 4, 5): 1})
    job = scheduler.enqueue("interrupted", (1, 2, 3, 4, 5))
    assert slots.tick(scheduler).tokens_advanced == 2
    first_sid = slots.opened[0][0]
    scheduler.enqueue("lowest waiting", (8,), priority_score=5)
    scheduler.enqueue("highest waiting", (9,), priority_score=10)

    assert slots.tick(scheduler, pending_requests=1).aborted_for_foreground
    assert scheduler.stats()["active_job"] is None
    assert scheduler.stats()["queued_jobs"] == 2

    result = slots.tick(scheduler)
    assert result.job_id == job.job_id
    assert slots.opened[-1][0] != first_sid
    assert slots.chunks[:2] == [(1, 2, 3), (1, 2, 3)]
    assert slots.tick(scheduler).completed_and_pinned
    assert slots.tick(scheduler).completed_and_pinned
    assert [name for name, _ in slots.pinned] == ["interrupted", "highest waiting"]
    assert not slots.tick(scheduler).ran


def test_opt_out_pauses_and_resumes_an_open_slot_without_restarting():
    scheduler = replay.BackgroundPrefixPinReplayerV3(
        slice_tokens=2, abort_active_job_on_foreground_arrival=False
    )
    slots = ReplaySlots()
    scheduler.enqueue("prefix", range(4))
    assert slots.tick(scheduler).tokens_advanced == 2

    paused = slots.tick(scheduler, active_decode_sessions=1)
    assert not paused.ran and not paused.aborted_for_foreground
    assert len(slots.live) == 1 and not slots.aborted
    assert slots.tick(scheduler).completed_and_pinned
    assert len(slots.opened) == 1
    assert slots.chunks == [(0, 2, 2), (2, 2, 4)]


def test_exact_prefix_dedup_boosts_priority_and_keeps_top_jobs():
    scheduler = replay.BackgroundPrefixPinReplayerV3(max_queued_jobs=2)
    slots = ReplaySlots()
    assert scheduler.enqueue("empty", []) is None
    job = scheduler.enqueue("original", [1, 2], priority_score=1)
    scheduler.enqueue("distinct extension", (1, 2, 3), priority_score=5)
    boosted = scheduler.enqueue("alias", (1, 2), priority_score=10)
    demoted = scheduler.enqueue("other alias", (1, 2), priority_score=0)
    assert boosted.job_id == job.job_id and boosted.priority_score == 10
    assert demoted.priority_score == 10 and job.priority_score == 1
    assert scheduler.enqueue("evict self", (9,), priority_score=2) is None
    scheduler.enqueue("replace extension", (3, 2, 1), priority_score=6)

    assert slots.tick(scheduler).job_id == job.job_id
    assert slots.tick(scheduler).name == "replace extension"
    assert slots.pinned == [("original", (1, 2)), ("replace extension", (3, 2, 1))]
    assert not slots.tick(scheduler).ran


def test_bundle_order_is_preserved_and_already_pinned_jobs_never_open():
    scheduler = replay.BackgroundPrefixPinReplayerV3(max_queued_jobs=3)
    slots = ReplaySlots()
    bundle_queue = (("first", (9,)), ("second", (4,)), ("third", (7,)), ("last", (1,)))
    assert scheduler.enqueue_batch(bundle_queue) == 3
    assert slots.tick(scheduler, is_already_pinned_fn=lambda tokens: tokens == (9,)).name == "second"
    assert slots.tick(scheduler).name == "third"
    assert not slots.tick(scheduler).ran
    assert [tokens for _, tokens in slots.opened] == [(4,), (7,)]
    assert scheduler.stats()["already_pinned_skips"] == 1


@pytest.mark.parametrize("length,cached,slice_size", [(4, 4, 2), (8, 3, 2), (13, 2, 4)])
def test_each_tick_advances_at_most_one_slice_and_pins_only_full_prefix(
    length, cached, slice_size
):
    tokens = tuple(range(length))
    scheduler = replay.BackgroundPrefixPinReplayerV3(page_size=8, slice_tokens=slice_size)
    slots = ReplaySlots({tokens: cached})
    scheduler.enqueue("system tools", tokens)

    remaining = length - cached
    while remaining > slice_size:
        tick = slots.tick(scheduler)
        assert tick.ran and tick.tokens_advanced == slice_size
        assert not tick.completed_and_pinned and not slots.pinned
        remaining -= slice_size

    last = slots.tick(scheduler)
    assert last.ran and last.tokens_advanced == remaining
    assert last.completed_and_pinned
    assert slots.pinned == [("system tools", tokens)]
    assert len(slots.opened) == 1 and not slots.live
    assert all(budget == slice_size for _, budget, _ in slots.chunks)
    assert scheduler.stats() == {
        "queued_jobs": 0,
        "active_job": None,
        "jobs_completed": 1,
        "tokens_replayed": length - cached,
        "foreground_aborts": 0,
        "already_pinned_skips": 0,
    }


def test_enqueue_and_stats_remain_available_during_engine_callback():
    scheduler = replay.BackgroundPrefixPinReplayerV3(slice_tokens=2)
    slots = ReplaySlots()
    job = scheduler.enqueue("active", range(5))
    entered, finish = Event(), Event()

    def advance(session_id, budget):
        entered.set()
        assert finish.wait(5)
        return slots.advance(session_id, budget)

    def use_queue():
        duplicate = scheduler.enqueue("active alias", range(5), priority_score=20)
        scheduler.enqueue("waiting", (99,))
        return duplicate, scheduler.stats(), slots.tick(scheduler)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tick = pool.submit(slots.tick, scheduler, advance_chunk_fn=advance)
        try:
            assert entered.wait(5)
            duplicate, stats, competing_tick = pool.submit(use_queue).result(timeout=5)
            assert duplicate.job_id == job.job_id
            assert stats["queued_jobs"] == 1 and stats["active_job"] is not None
            assert not competing_tick.ran
        finally:
            finish.set()
        assert tick.result(timeout=5).tokens_advanced == 2
    assert len(slots.chunks) == 1


@pytest.mark.parametrize("callback", ["open_replay_fn", "advance_chunk_fn", "finalize_pin_fn"])
def test_callback_failure_releases_unpinned_slot_and_surfaces_error(callback):
    scheduler = replay.BackgroundPrefixPinReplayerV3()
    slots = ReplaySlots()
    scheduler.enqueue("failure", (1,), priority_score=2)
    scheduler.enqueue("next", (2,))

    def fail(*args):
        if callback == "open_replay_fn":
            slots.open(*args)
        raise RuntimeError("engine failure")

    with pytest.raises(RuntimeError, match="engine failure"):
        slots.tick(scheduler, **{callback: fail})
    assert len(slots.aborted) == 1 and not slots.live
    assert scheduler.stats()["jobs_completed"] == 0
    assert slots.tick(scheduler).name == "next"


def test_cython_translates_prefix_warmup_replayer(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "prefix_warmup_replayer.c"
    result = subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(replay.__file__))],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Cython {cython.__version__}:\n{result.stderr}"
    assert output.stat().st_size > 0
