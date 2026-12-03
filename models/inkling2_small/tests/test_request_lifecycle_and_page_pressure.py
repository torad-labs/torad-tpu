"""Stream-level regressions for stalled and failing scheduler requests."""

import queue
import threading

import pytest

from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
from models.inkling2_small.tests.test_live_preemption import FakeEngine, fresh_stream, run_decode
from models.inkling2_small.tests.test_scheduler import _CountingVocabTokenizer, _ScriptedEngine


def _submit(scheduler, prompt):
    return scheduler.submit(prompt, max_tokens=5, temperature=0, top_p=1)


def _terminal(out):
    terminals = []
    while (item := out.get(timeout=2)) is not None:
        if "error" in item or item.get("done"):
            terminals.append(item)
    assert len(terminals) == 1
    with pytest.raises(queue.Empty):
        out.get_nowait()
    return terminals[0]


def _assert_deadline(out):
    terminal = _terminal(out)
    assert terminal["http_status"] == 504
    assert terminal["error_code"] == "deadline_already_expired"


@pytest.mark.parametrize("location", ["queue", "prefill"])
def test_default_deadline_closes_stalled_stream_and_releases_its_slot(monkeypatch, location):
    monkeypatch.setenv("TORAD_TPU_DEFAULT_REQUEST_DEADLINE_S", "0.15")
    entered, release = threading.Event(), threading.Event()

    class StalledPrefill(_ScriptedEngine):
        def prefill_one_chunk(self, sid, **kwargs):
            if self.sessions[sid].prefill_tokens == [42]:
                entered.set()
                if location == "queue":
                    assert release.wait(2)
                return 0, None
            return super().prefill_one_chunk(sid, **kwargs)

    engine = StalledPrefill(max_slots=1)
    scheduler = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(), max_batch_size=1)
    try:
        _, stalled = _submit(scheduler, [42])
        assert entered.wait(2)
        if location == "queue":
            req_id, waiting = scheduler.submit(
                [99], max_tokens=5, temperature=0, top_p=1, deadline_at=0,
            )
            release.set()
            _assert_deadline(waiting)
            assert not any(req_id in event for event in engine.events)
        _assert_deadline(stalled)
        assert not engine.sessions
        _, healthy = _submit(scheduler, [23])
        assert _terminal(healthy)["done"]
    finally:
        release.set()
        scheduler.stop()


def test_loop_ticks_with_work_do_not_reset_stall_age():
    now = [0.0]
    watchdog = SchedulerHangWatchdogV3(clock_fn=lambda: now[0], environ={})
    watchdog.heartbeat("decode", active_work=1, decode_step=True)
    for now[0] in (1.0, 2.0, 3.0):
        watchdog.heartbeat(active_work=1, loop_tick=True)
    assert watchdog.status()["stall_seconds"] == 3.0


def test_transient_restore_failure_preserves_paused_stream():
    from models.inkling2_small.serving.live_preemption import LivePreemptionCoordinatorV3

    engine = FakeEngine()
    coordinator = LivePreemptionCoordinatorV3()
    act = fresh_stream(engine, "paused", "tenant")
    run_decode(engine, act, 6)
    coordinator.suspend_active_decode(engine, act, now=1)
    open_session = engine.open_session

    def fail_once(_sid):
        raise OSError("temporarily unavailable")

    engine.open_session = fail_once
    with pytest.raises(OSError):
        coordinator.pop_and_resume_next(engine, now=2)
    assert coordinator.next_to_resume().act is act
    while not act.req.out_queue.empty():
        item = act.req.out_queue.get_nowait()
        assert item is not None and not (isinstance(item, dict) and "error" in item)
    engine.open_session = open_session
    assert coordinator.pop_and_resume_next(engine, now=3) is act
