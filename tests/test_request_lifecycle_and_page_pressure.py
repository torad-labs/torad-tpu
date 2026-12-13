"""Stream-level regressions for stalled and failing scheduler requests."""

import queue
import threading

import pytest

from torad_tpu.engine.watchdog import SchedulerHangWatchdogV3
from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler
from tests.test_live_preemption import FakeEngine, fresh_stream, run_decode
from tests.test_scheduler import _CountingVocabTokenizer, _ScriptedEngine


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


def test_fresh_slot_pressure_is_temporary_http_overload():
    from fastapi.testclient import TestClient

    from tests.test_http_app_stabilization_e2e import Tokenizer, make_app
    from torad_tpu.engine.interface import SessionSlotUnavailable

    class Occupied(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens, **options):
            raise SessionSlotUnavailable("previous turn is still parking")

    scheduler = AsyncLiveTPUv3Scheduler(Occupied(), Tokenizer(), use_dspark=False)
    with TestClient(make_app(scheduler)) as client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hello"}], "max_tokens": 1,
        })
        assert response.status_code == 503, response.text
        assert response.json()["error"]["code"] == "overloaded"


def test_no_physical_slot_does_not_destroy_a_paused_stream():
    from torad_tpu.engine.executor import LiveTPUv3Engine
    from torad_tpu.scheduler.preemption import LivePreemptionCoordinatorV3

    engine = FakeEngine(max_slots=1)
    coordinator = LivePreemptionCoordinatorV3()
    act = fresh_stream(engine, "paused", "tenant")
    run_decode(engine, act, 10)
    coordinator.suspend_active_decode(engine, act)
    busy = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    busy._exec_lock = threading.RLock()
    busy._free_slots = []
    busy.max_slots = 1
    busy.sessions = {}
    busy._numerical_canary_probe_sid = busy._async_turn_parker = None
    busy.drain_async_reclaims = lambda: 0
    open_slot = engine.open_session
    engine.open_session = busy.open_session
    with pytest.raises(RuntimeError, match="slots are occupied"):
        coordinator.pop_and_resume_next(engine)
    assert coordinator.next_to_resume().act is act
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 1
    engine.open_session = open_slot
    assert coordinator.pop_and_resume_next(engine) is act


def test_failed_suspension_after_slot_release_does_not_drop_healthy_peer(stepped_scheduler):
    from tests.support.engines import NoPrefillReservations

    class Engine(FakeEngine, NoPrefillReservations):
        draft_depth = 0

        def close_session(self, session_id, *, commit_turn=True):
            super().close_session(session_id, commit_turn=commit_turn)
            if session_id == "lost":
                raise TypeError("close failed after slot release")

        def decode_step_plain(self, session_ids, input_tokens, **options):
            for sid, token in zip(session_ids, input_tokens, strict=True):
                self.sessions[sid].token_ids.append(token)
            return [7] * len(session_ids)

    engine = Engine()
    scheduler = stepped_scheduler(engine, _CountingVocabTokenizer(), use_dspark=False)
    lost = fresh_stream(engine, "lost", "one")
    peer = fresh_stream(engine, "peer", "two")
    scheduler._active.extend((lost, peer))
    scheduler._suspend_victims([lost], page_pressure=True)
    scheduler._run_decode_groups(engine.max_context, [])
    assert peer.tpu_emitted_tokens == 1 and "peer" in engine.sessions
    assert _terminal(lost.req.out_queue).get("error")
    assert engine.closed == [("lost", False)]


def test_scheduler_join_timeout_cannot_close_session_storage_under_a_dispatch():
    from types import SimpleNamespace

    from torad_tpu.engine.sessions.shutdown import SessionShutdown

    dispatch = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Blocked(_ScriptedEngine):
        def begin_prefill(self, *args, **kwargs):
            dispatch.set()
            assert release.wait(3)
            return super().begin_prefill(*args, **kwargs)

    engine = Blocked()
    engine.session_shutdown = SessionShutdown(
        storage=SimpleNamespace(close=closed.set), parker=None, snapshots=None, mirror=None,
    )
    scheduler = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(), use_dspark=False)
    try:
        _submit(scheduler, [7])
        assert dispatch.wait(2)
        scheduler.stop(timeout=0)
        with pytest.raises(TimeoutError):
            engine.session_shutdown.close(timeout=0.05)
        assert not closed.is_set()
    finally:
        release.set()
        scheduler.stop(timeout=None)
    assert closed.wait(2)
    assert not engine.sessions


def test_transient_restore_failure_preserves_paused_stream():
    from torad_tpu.scheduler.preemption import LivePreemptionCoordinatorV3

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
