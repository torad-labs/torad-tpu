"""Watchdog timing, scheduler heartbeats, serving health, and process wiring."""

import io
from pathlib import Path
from queue import Queue
from threading import Event, Thread, enumerate as threads
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.http_app import build_v3_app
from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
from models.inkling2_small.tests.test_background_warmer import server  # noqa: F401
from models.inkling2_small.tests.test_scheduler import _CountingVocabTokenizer, _ScriptedEngine
from scripts.build_binary import _collect_module_targets

_FATAL_HEADER = "[torad-tpu-watchdog] FATAL SCHEDULER HANG DETECTED:"
_WATCHDOG_THREAD = "torad-tpu-hang-watchdog"
_WAIT_S = 5.0


class _Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _DumpStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.finished = Event()
        self.finished_at = 0.0

    def flush(self):
        super().flush()
        if "\nThread 0x" in self.getvalue():
            self.finished_at = time.monotonic()
            self.finished.set()


@pytest.fixture
def running_scheduler():
    schedulers = []

    def make(engine=None, **kwargs):
        if engine is None:
            engine = _ScriptedEngine()
        engine.num_chips = 4
        engine.devices = []
        sched = AsyncLiveTPUv3Scheduler(engine, _CountingVocabTokenizer(), use_dspark=False, **kwargs)
        schedulers.append(sched)
        return sched

    yield make

    for sched in schedulers:
        sched.stop()


def _app(scheduler, **kwargs):
    tokenizer = getattr(scheduler, "tokenizer", _CountingVocabTokenizer())
    return build_v3_app(
        scheduler, tokenizer, model_id="watchdog-test", max_context=8192,
        enable_preemption_watcher=False, **kwargs,
    )


def _submit(scheduler, tokens):
    return scheduler.submit(tokens, max_tokens=4, temperature=0.0, top_p=1.0)[1]


def test_long_idle_does_not_count_toward_busy_stall():
    clock = _Clock()
    scheduler = SimpleNamespace(_active=[], _inbox=Queue())
    watchdog = SchedulerHangWatchdogV3(scheduler, environ={}, clock_fn=clock)

    clock.advance(12 * 3600)
    assert not watchdog.check_once()
    assert watchdog.stall_seconds == 0.0

    scheduler._inbox.put(object())
    clock.advance(1)
    assert not watchdog.check_once()
    assert watchdog.status()["active_work"] == 1
    assert watchdog.stall_seconds == 1.0


def test_watchdog_env_defaults_invalid_values_and_override(monkeypatch):
    keys = {
        "ENABLED": "1",
        "DECODE_STALL_S": "90",
        "PREFILL_STALL_S": "120",
        "WARMUP_STALL_S": "300",
        "OFFLOAD_STALL_S": "120",
        "EXIT_GRACE_S": "10",
        "POLL_INTERVAL_S": "1.0",
    }
    defaults = {
        "decode_stall_s": 90.0, "prefill_stall_s": 120.0, "warmup_stall_s": 300.0,
        "offload_stall_s": 120.0, "exit_grace_s": 10.0, "poll_interval_s": 1.0,
    }
    for key in keys:
        monkeypatch.delenv(f"TORAD_TPU_WATCHDOG_{key}", raising=False)
    watchdog = SchedulerHangWatchdogV3()
    assert watchdog.enabled and watchdog.status()["thresholds"] == defaults

    watchdog = SchedulerHangWatchdogV3(environ={f"TORAD_TPU_WATCHDOG_{k}": v for k, v in keys.items()})
    assert watchdog.enabled and watchdog.status()["thresholds"] == defaults

    watchdog = SchedulerHangWatchdogV3(
        environ={
            "TORAD_TPU_WATCHDOG_ENABLED": "",
            "TORAD_TPU_WATCHDOG_DECODE_STALL_S": "invalid",
            "TORAD_TPU_WATCHDOG_PREFILL_STALL_S": "",
            "TORAD_TPU_WATCHDOG_WARMUP_STALL_S": "nan",
            "TORAD_TPU_WATCHDOG_OFFLOAD_STALL_S": "inf",
            "TORAD_TPU_WATCHDOG_EXIT_GRACE_S": "-1",
            "TORAD_TPU_WATCHDOG_POLL_INTERVAL_S": "0",
        },
        exit_grace_s=3.0,
    )
    thresholds = watchdog.status()["thresholds"]
    assert watchdog.enabled
    assert thresholds.pop("poll_interval_s") > 0.0
    assert thresholds == {k: v for k, v in (defaults | {"exit_grace_s": 3.0}).items() if k != "poll_interval_s"}


@pytest.mark.parametrize("opt_out", ["0", "false", "no", "off"])
def test_env_opt_out_never_starts_or_trips(opt_out, monkeypatch):
    monkeypatch.setenv("TORAD_TPU_WATCHDOG_ENABLED", opt_out)
    watchdog = SchedulerHangWatchdogV3(SimpleNamespace(_thread=Thread()), dump_stream=io.StringIO())
    watchdog.start()
    try:
        assert not watchdog.enabled
        assert not watchdog.running
        assert not watchdog.check_once()
        assert watchdog.healthy and not watchdog.traceback_dumped
    finally:
        watchdog.stop()


def test_each_prefill_chunk_renews_the_stall_budget(running_scheduler):
    clock = _Clock()
    entered, resume = Queue(), Queue()
    watchdog = SchedulerHangWatchdogV3(environ={}, clock_fn=clock, prefill_stall_s=10, dump_stream=io.StringIO())

    class SlowPrefill(_ScriptedEngine):
        def prefill_one_chunk(self, sid, **kwargs):
            clock.advance(6)
            entered.put(None)
            resume.get(timeout=_WAIT_S)
            return super().prefill_one_chunk(sid, **kwargs)

    scheduler = running_scheduler(SlowPrefill(), hang_watchdog=watchdog)
    out = _submit(scheduler, [123] * (512 * 4))
    try:
        for completed in range(4):
            entered.get(timeout=_WAIT_S)
            assert not watchdog.check_once()
            snapshot = watchdog.status()
            assert snapshot["phase"] == "prefill"
            assert snapshot["prefill_steps"] == completed
            assert snapshot["stall_seconds"] == 6
            resume.put(None)
        while True:
            item = out.get(timeout=_WAIT_S)
            assert item is not None and "error" not in item, item
            if item.get("done"):
                break
        assert clock() > 10 and watchdog.healthy
        assert watchdog.status()["prefill_steps"] == 4
    finally:
        for _ in range(4):
            resume.put(None)


def test_prefill_hang_is_detected_after_only_request_leaves_queue(running_scheduler):
    clock = _Clock()
    entered, release = Event(), Event()
    watchdog = SchedulerHangWatchdogV3(environ={}, clock_fn=clock, prefill_stall_s=10, dump_stream=io.StringIO())

    class BlockedPrefill(_ScriptedEngine):
        def begin_prefill(self, sid, prompt_tokens):
            entered.set()
            assert release.wait(_WAIT_S)
            return super().begin_prefill(sid, prompt_tokens)

    scheduler = running_scheduler(BlockedPrefill(), hang_watchdog=watchdog)
    try:
        _submit(scheduler, [123])
        assert entered.wait(_WAIT_S)
        assert not scheduler._pending and not scheduler._prefilling and not scheduler._active
        clock.advance(11)
        assert watchdog.check_once()
        snapshot = watchdog.status()
        assert snapshot["stall_reason"] == "phase_prefill_stalled"
        assert snapshot["active_work"] == 1
        assert snapshot["stall_seconds"] == 11
    finally:
        release.set()


def test_decode_stall_reports_503_and_metrics_dumps_once_and_fires_exit_code(running_scheduler):
    clock = _Clock()
    entered, release, fired = Event(), Event(), Event()
    stream = _DumpStream()
    exit_codes = []

    def fatal(code):
        exit_codes.append(code)
        fired.set()

    class BlockedDecode(_ScriptedEngine):
        def decode_step_plain(self, *args, **kwargs):
            entered.set()
            assert release.wait(_WAIT_S)
            return super().decode_step_plain(*args, **kwargs)

    scheduler = running_scheduler(BlockedDecode())
    memory_probes = []

    def memory_stats():
        memory_probes.append(True)
        return {"bytes_in_use": 1024**3}

    scheduler.engine.devices = [SimpleNamespace(memory_stats=memory_stats)]
    watchdog = SchedulerHangWatchdogV3(
        environ={}, clock_fn=clock, decode_stall_s=1, poll_interval_s=0.005,
        exit_grace_s=0, dump_stream=stream, on_fatal_hang=fatal,
    )
    app = _app(scheduler, hang_watchdog=watchdog, clock_fn=clock)
    assert app.state.hang_watchdog is scheduler.hang_watchdog is watchdog
    assert not watchdog.running

    with TestClient(app) as client:
        try:
            assert client.get("/health").json()["chip0_hbm_gib"] == 1
            _submit(scheduler, [123])
            assert entered.wait(_WAIT_S)
            clock.advance(2)
            assert fired.wait(_WAIT_S)
            assert exit_codes == [86]
            assert watchdog.check_once() and watchdog.check_once()
            assert stream.getvalue().count(_FATAL_HEADER) == 1
            assert "decode_step_plain" in stream.getvalue()

            health = client.get("/health")
            assert health.status_code == 503
            payload = health.json()
            expected = {
                "status": "stalled", "scheduler_alive": True, "watchdog_healthy": False,
                "watchdog_stalled": True, "watchdog_phase": "decode", "watchdog_stall_seconds": 2,
            }
            assert {key: payload[key] for key in expected} == expected
            assert memory_probes == [True]
            metrics = client.get("/metrics").json()["hang_watchdog"]
            assert metrics == watchdog.status()
            assert metrics["stall_reason"] == "phase_decode_stalled"
            assert metrics["active_work"] == 1 and metrics["prefill_steps"] == 1
            assert metrics["traceback_dumped"] and metrics["fatal_triggered"]
        finally:
            release.set()
    assert not watchdog.running


def test_dead_scheduler_reports_unhealthy_then_dumps_and_fires_after_grace():
    thread = Thread(target=lambda: None)
    thread.start()
    thread.join()
    scheduler = SimpleNamespace(
        _thread=thread, _stop_ev=Event(), _active=[], _pending=[], _prefilling=[],
        engine=SimpleNamespace(num_chips=4, devices=[]), use_dspark=False,
    )
    stream = _DumpStream()
    fired = Event()
    fired_at = []

    def fatal():
        fired_at.append(time.monotonic())
        fired.set()

    watchdog = SchedulerHangWatchdogV3(
        environ={}, dump_stream=stream, on_fatal_hang=fatal, poll_interval_s=0.005, exit_grace_s=0.1,
    )
    app = _app(scheduler, hang_watchdog=watchdog)
    health = TestClient(app).get("/health")
    assert health.status_code == 503 and health.json()["status"] == "unhealthy"
    assert scheduler.hang_watchdog is watchdog and not watchdog.running

    with TestClient(app) as client:
        assert fired.wait(_WAIT_S)
        assert fired_at[0] - stream.finished_at >= 0.1
        assert watchdog.stall_reason == "scheduler_thread_dead"
        assert watchdog.check_once() and stream.getvalue().count(_FATAL_HEADER) == 1
        health = client.get("/health")
        assert health.status_code == 503 and health.json()["status"] == "stalled"
        assert not health.json()["scheduler_alive"]
    assert not watchdog.running


def test_intentional_scheduler_stop_is_unhealthy_but_not_fatal(running_scheduler):
    scheduler = running_scheduler()
    fired = Event()
    watchdog = SchedulerHangWatchdogV3(
        environ={}, poll_interval_s=0.005, exit_grace_s=0, dump_stream=io.StringIO(), on_fatal_hang=fired.set,
    )
    with TestClient(_app(scheduler, hang_watchdog=watchdog)) as client:
        scheduler.stop()
        assert not watchdog.check_once()
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unhealthy"
        assert not health.json()["scheduler_alive"]
        assert not health.json()["watchdog_healthy"]
        assert not health.json()["watchdog_stalled"]
    assert not fired.is_set() and not watchdog.traceback_dumped


def test_stopping_watchdog_cancels_exit_grace():
    clock = _Clock()
    fired = Event()
    stream = _DumpStream()
    watchdog = SchedulerHangWatchdogV3(
        environ={}, clock_fn=clock, decode_stall_s=1, poll_interval_s=0.005,
        exit_grace_s=60, dump_stream=stream, on_fatal_hang=fired.set,
    )
    watchdog.start()
    try:
        watchdog.heartbeat("decode", active_work=1)
        clock.advance(2)
        assert stream.finished.wait(_WAIT_S)
        assert watchdog.stalled and watchdog.running
    finally:
        watchdog.stop()
    assert not watchdog.running
    assert not fired.is_set() and not watchdog.fatal_triggered


def test_default_app_watchdog_starts_only_with_lifespan(running_scheduler, monkeypatch):
    monkeypatch.setenv("TORAD_TPU_WATCHDOG_ENABLED", "1")
    scheduler = running_scheduler()
    app = _app(scheduler)
    watchdog = app.state.hang_watchdog
    assert scheduler.hang_watchdog is watchdog
    client = TestClient(app)
    assert client.get("/health").status_code == 200 and not watchdog.running
    with client:
        assert watchdog.running
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["watchdog_healthy"]
        app.state.preemption_watcher.mark_draining()
        health = client.get("/health")
        assert health.status_code == 503 and health.json()["status"] == "draining"
    assert not watchdog.running


@pytest.mark.parametrize("enter_lifespan", [True, False], ids=["serving", "uvicorn-error"])
def test_gguf_server_starts_and_stops_watchdog(server, monkeypatch, enter_lifespan):
    monkeypatch.setenv("TORAD_TPU_WATCHDOG_ENABLED", "1")
    monkeypatch.setenv("TORAD_TPU_STAGED_WARMUP", "0")
    run, _, _ = server
    watchdogs = []
    original_threads = {t for t in threads() if t.name == _WATCHDOG_THREAD}

    def run_uvicorn(app, **_kwargs):
        watchdog = app.state.hang_watchdog
        watchdogs.append(watchdog)
        assert watchdog.running
        if not enter_lifespan:
            raise RuntimeError("uvicorn failed before lifespan")
        with TestClient(app) as client:
            assert client.get("/health").json()["watchdog_healthy"] is True
            assert client.get("/metrics").json()["hang_watchdog"]["running"] is True
        assert not watchdog.running

    if enter_lifespan:
        run(lambda **_: None, run_uvicorn, lambda *_a, **_kw: None)
    else:
        with pytest.raises(RuntimeError, match="uvicorn failed before lifespan"):
            run(lambda **_: None, run_uvicorn, lambda *_a, **_kw: None)
    assert len(watchdogs) == 1 and not watchdogs[0].running
    assert {t for t in threads() if t.name == _WATCHDOG_THREAD} == original_threads


def test_binary_manifest_includes_watchdog_module():
    root = Path(__file__).resolve().parents[3]
    targets = _collect_module_targets(root)
    assert "models.inkling2_small.serving.hang_watchdog" in {target.dotted_name for target in targets}


def test_active_xla_compile_uses_warmup_threshold_without_false_decode_stall():
    clock = _Clock()
    in_flight = {"decode_top_p_b1": object()}
    scheduler = SimpleNamespace(
        _active=[object()],
        _inbox=Queue(),
        engine=SimpleNamespace(_compiles_in_flight=in_flight),
    )
    watchdog = SchedulerHangWatchdogV3(
        scheduler,
        environ={},
        clock_fn=clock,
        decode_stall_s=30.0,
        warmup_stall_s=300.0,
        dump_stream=io.StringIO(),
    )
    watchdog.heartbeat("decode", active_work=1)
    clock.advance(120.0)
    assert not watchdog.check_once()
    assert watchdog.healthy
    assert watchdog.status()["threshold_seconds"] == 300.0

    # Once the compile finishes (or exceeds warmup_stall_s), normal decode stall detection resumes.
    in_flight.clear()
    assert watchdog.status()["threshold_seconds"] == 30.0
    assert watchdog.check_once()
    assert watchdog.stall_reason == "phase_decode_stalled"


def test_watchdog_auto_detects_dead_scheduler_detok_thread():
    clock = _Clock()
    scheduler = SimpleNamespace(
        _thread=SimpleNamespace(is_alive=lambda: True),
        _detok_thread=SimpleNamespace(is_alive=lambda: False),
        _active=[],
        _inbox=Queue(),
    )
    watchdog = SchedulerHangWatchdogV3(
        scheduler,
        environ={},
        clock_fn=clock,
        dump_stream=io.StringIO(),
    )
    assert watchdog.status()["detokenizer_alive"] is False
    assert watchdog.healthy is False
    assert watchdog.check_once() is True
    assert watchdog.stall_reason == "detokenizer_thread_dead"
