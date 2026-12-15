"""CPU-only matrix checks: real Messages streaming, scheduling and resource ownership."""

import asyncio
import json
import threading
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import jax
import pytest

from models.inkling2_small.serving import http_app, prefill_ici
from models.inkling2_small.serving.config import ServerConfig
from models.inkling2_small.serving.startup import ServingRuntime
from models.inkling2_small.tests.test_http_app_stabilization_e2e import Tokenizer
from scripts import benchmark, serve


def _trace(tmp_path, *, cold=None, follow=None, content: str | list = "next"):
    path = tmp_path / "pair.json"
    history = [{"role": "user", "content": "shared history " * 20}]
    path.write_text(json.dumps({
        "cold": {"messages": history, **(cold or {})},
        "followup": {"messages": [*history, {"role": "assistant", "content": "ok"},
                                  {"role": "user", "content": content}], **(follow or {})},
    }))
    return path


def _args(tmp_path, **overrides):
    defaults = {
        "bench_traces": None, "bench_modes": ["plain", "dspark"], "bench_batches": [1, 4], "bench_lengths": None,
        "bench_output_tokens": 8, "bench_temperature": None, "bench_top_p": None, "bench_no_resume": False,
        "bench_out": tmp_path / "results" / "out.json",
    }
    return Namespace(**{**defaults, **overrides})


def test_scoped_warmup_uses_dispatch_modes_not_sampling_labels(tmp_path):
    args = _args(tmp_path)
    config = ServerConfig()
    spec = serve.build_matrix_warmup_spec(args, config)
    assert spec.decode_batches == (1, 2, 4)
    assert spec.sampling_modes == ("full_vocab",)
    assert not spec.include_vision
    assert {(d.batch_size, d.plain, d.stochastic_mode) for d in spec.to_warmup_tier().decode} == {
        (batch, plain, "full_vocab") for batch in (1, 2, 4) for plain in (True, False)
    }
    sampled = {"temperature": .7, "top_p": .9}
    args.bench_traces = [_trace(tmp_path, cold=sampled, follow=sampled)]
    spec = serve.build_matrix_warmup_spec(args, config)
    assert spec.sampling_modes == ("top_p",)
    assert not spec.include_vision
    args.bench_temperature = 0.
    assert serve.build_matrix_warmup_spec(args, config).sampling_modes == ("full_vocab",)
    args.bench_temperature = None
    for image in ("image", "image_url"):
        args.bench_traces = [_trace(tmp_path, follow=sampled, content=[{"type": image}])]
        spec = serve.build_matrix_warmup_spec(args, config)
        assert set(spec.sampling_modes) == {"full_vocab", "top_p"}
        assert spec.include_vision


def test_matrix_cli_scopes_only_matrix_warmup_and_keeps_serve_defaults(tmp_path, monkeypatch):
    calls = []
    warmer = Mock()

    @contextmanager
    def prepare(config, **kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(config=config, engine=None, tokenizer=None, warmer=warmer)

    monkeypatch.setattr(serve, "prepare_server", prepare)
    monkeypatch.setattr(prefill_ici, "ensure_v5p_libtpu_flags", lambda: None)
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="tpu")] * 4)
    matrix = Mock(return_value=0)
    production = Mock(return_value=0)
    monkeypatch.setattr(serve, "_run_matrix", matrix)
    monkeypatch.setattr(serve, "run_server", production)
    monkeypatch.setattr(serve, "run_startup_coherence_and_bench", Mock(return_value={}))
    monkeypatch.setattr(serve, "serve_http", Mock(return_value=0))
    common = ["--model", "fixture", "--bench-out", str(tmp_path / "result.json")]
    assert serve.main(common) == 0
    assert not calls
    assert production.call_args.args[0].default_temperature == 1.
    assert serve.main([*common, "--bench"]) == 0
    warmer.enqueue_cache_publish.assert_called_once_with()
    assert calls.pop() == {"warmup": "all", "warmup_spec": None}
    assert serve.main([*common, "--bench-matrix", "--no-warmup"]) == 0
    assert calls.pop() == {"warmup": "none", "warmup_spec": None}
    assert serve.main([*common, "--bench-matrix", "--bench-batches", "1", "4", "--bench-modes", "plain", "dspark",
                       "--bench-temperature", "0.7", "--bench-top-p", "0.9", "--bench-no-resume"]) == 0
    args = matrix.call_args.args[1]
    assert args.bench_no_resume
    assert calls.pop() == {"warmup": "all", "warmup_spec": args.bench_spec}
    assert args.bench_spec.decode_batches == (1, 2, 4)
    assert args.bench_spec.sampling_modes == ("top_p",)


@pytest.mark.parametrize("flag,value", [
    ("--bench-temperature", "-0.01"), ("--bench-temperature", "nan"),
    ("--bench-top-p", "0"), ("--bench-top-p", "1.1"),
])
def test_bad_sampling_fails_before_tpu_startup(flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        serve.main(["--model", "fixture", "--bench-matrix", flag, value])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


async def _serve_usage(send, tokens=20):
    await send({"type": "http.response.start", "status": 200})
    for event in [
        {"type": "message_start", "message": {"usage": {
            "input_tokens": tokens, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 1,
        }}},
        {"type": "message_delta", "usage": {
            "input_tokens": tokens - 12, "cache_read_input_tokens": 9, "cache_creation_input_tokens": 3,
            "output_tokens": 2,
        }, "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]:
        await send({"type": "http.response.body", "body": ("data: " + json.dumps(event) + "\n\n").encode()})


def test_explicit_wire_sampling_and_terminal_usage_overrides():
    sent = []

    async def app(scope, receive, send):
        sent.append(json.loads((await receive())["body"]))
        await _serve_usage(send)

    bodies = [{}, {"temperature": .7, "top_p": .9, "max_tokens": 3},
              {"temperature": .6, "top_p": None, "stream": False}]
    row = asyncio.run(benchmark.measure_wave(app, bodies, 4, SimpleNamespace(count=0, seconds=0), lambda: 0))
    assert row["sampling"] == {"temperature": [0., .7, .6], "top_p": [1., .9, 1.], "mode": "mixed"}
    assert row["persistent_cache_hits"] == row["persistent_cache_misses"] == 0
    assert row["request_cache_read_tokens"] == 27
    assert all(r["input_tokens"] == 8 and r["cache_creation_input_tokens"] == 3 and
               r["rendered_input_tokens"] == 20 for r in row["requests"])
    assert [(r["temperature"], r["top_p"], r["max_tokens"]) for r in sent] == [(0., 1., 4), (.7, .9, 3), (.6, 1., 4)]
    assert all(r["stream"] for r in sent)
    sent.clear()
    row = asyncio.run(benchmark.measure_wave(app, bodies, 4, benchmark.CompileMeter(), lambda: 0,
                                              override_temperature=0., override_top_p=.6))
    assert row["sampling"] == {"temperature": 0., "top_p": .6, "mode": "greedy"}
    assert all(r["temperature"] == 0. and r["top_p"] == .6 for r in sent)
    assert benchmark.resolve_request_sampling({"temperature": None}, default_temperature=.3) == (.3, 1., "full_vocab")


def test_key_is_canonical_and_covers_model_workload_and_static_shapes():
    pairs = [({"messages": ["a"], "system": "prompt"}, {"messages": ["a", "b"]})]
    digest = benchmark.compute_workload_digest(pairs, 8)
    assert digest == benchmark.compute_workload_digest(
        [({"system": "prompt", "request_id": "new", "messages": ["a"]}, pairs[0][1])], 8,
    )
    assert digest != benchmark.compute_workload_digest(pairs, 9)
    assert digest != benchmark.compute_workload_digest([(pairs[0][0], {"messages": ["a", "c"]})], 8)
    engine = SimpleNamespace(max_slots=1, abi_spec=SimpleNamespace(abi_digest=lambda: "abi"),
                             compile_cache_static_params=lambda: {"kv_mode": "int8"})
    config = benchmark.compute_engine_config_digest(engine)
    engine.compile_cache_static_params = lambda: {"kv_mode": "int4"}
    assert benchmark.compute_engine_config_digest(engine) != config
    key, fields = benchmark.make_cell_key(
        workload_digest=digest, model_revision="v1", engine_config_digest=config,
        mode="plain", concurrency=1, sampling={"temperature": 0.}, trial=1, phase="cold",
    )
    assert len(fields) == 8 and len(key) == 64
    for field in fields:
        assert benchmark.make_cell_key(**{**fields, field: "changed"})[0] != key


def test_journal_survives_replace_failure_and_torn_tail(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "matrix.json"
    journal = Path(f"{path}.jsonl")
    store = benchmark.MatrixCheckpointStore(path, metadata={"runtime": {"jax": "fixture"}})
    report = {"cases": [{"cell_key": "cold"}], "coverage": {"incomplete": True}}
    store.record("case", report["cases"][0], report)
    first = json.loads(path.read_text())
    assert first["runtime"]["jax"] == "fixture"
    report["cases"].append({"cell_key": "followup"})
    with monkeypatch.context() as patch:
        patch.setattr(benchmark.os, "replace", Mock(side_effect=OSError("preempted")))
        with pytest.raises(OSError, match="preempted"):
            store.record("case", report["cases"][1], report)
    assert json.loads(path.read_text()) == first
    with journal.open("ab") as f:
        f.write(b'{"record_type": "case", "record": "\xe2')
    recovered = benchmark.MatrixCheckpointStore(path)
    assert set(recovered.completed) == {"cold", "followup"}
    recovered.record("case", {"cell_key": "next"}, report)
    path.write_text("{")
    assert set(benchmark.MatrixCheckpointStore(path).completed) == {"cold", "followup", "next"}
    store = benchmark.MatrixCheckpointStore(path, resume=False)
    assert not store.completed
    store.record("case", {"cell_key": "fresh"}, {"cases": [{"cell_key": "fresh"}]})
    assert len(journal.read_text().splitlines()) == 1
    assert set(benchmark.MatrixCheckpointStore(path).completed) == {"fresh"}


class Preempted(Exception):
    pass


def test_interrupted_between_compile_trials_resumes_without_rerunning_trial_one(tmp_path):
    path = tmp_path / "matrix.json"
    journal = Path(f"{path}.jsonl")
    meter = benchmark.CompileMeter()
    engine = SimpleNamespace(max_context=2048, max_slots=4, global_kv_pages=8, dspark_weights=None,
                             prefix_cache_stats=dict, clear_idle_prefix_cache=Mock())
    sent = []

    async def app(scope, receive, send):
        sent.append(json.loads((await receive())["body"]))
        if len(sent) == 1:
            meter.observe("/jax/core/compile/backend_compile_duration", 1.)
        await _serve_usage(send)

    def run(on_row):
        return asyncio.run(benchmark.run_serving_matrix(
            engine, lambda mode: nullcontext(app), [("history", lambda i: ({}, {"temperature": .5}), 1)],
            lambda _: 20, [1], 5, meter, 64, modes=["plain"], checkpoint_path=path, on_row=on_row,
        ))

    def preempt(row):
        if row["phase"] == "followup":
            raise Preempted

    with pytest.raises(Preempted):
        run(preempt)
    saved = json.loads(path.read_text())
    assert saved["coverage"]["planned_cells"] == 4
    assert saved["coverage"]["incomplete"] is True
    assert [json.loads(line)["record"] for line in journal.read_text().splitlines()] == saved["cases"]
    assert len(saved["cases"]) == len(sent) == 2

    # A VM given just the JSON must not drop its remaining cells on another interruption.
    journal.write_bytes(b"")
    with pytest.raises(Preempted):
        run(Mock(side_effect=Preempted))
    assert len(json.loads(path.read_text())["cases"]) == 1
    rows = []
    report = run(rows.append)
    assert rows == report["cases"]
    assert [(r["trial"], r["resumed"]) for r in rows] == [(1, True), (1, True), (2, False), (2, False)]
    assert len(sent) == len(journal.read_text().splitlines()) == 4
    assert engine.clear_idle_prefix_cache.call_args_list == [
        call(include_tiered_kv=True, clear_autopinned=True),
    ] * 2
    assert report["coverage"] == {
        "planned_cells": 4, "completed_cells": 4, "fresh_cells": 2, "resumed_cells": 2,
        "skipped_cells": 0, "failed_cells": 0, "incomplete": False,
    }
    assert run(None)["coverage"]["resumed_cells"] == 4
    assert len(sent) == len(journal.read_text().splitlines()) == 4


class DeviceStandIn:
    """Only the device is fake. A prefix exists only after this instance has served it."""

    max_context, max_slots, global_kv_pages = 8192, 4, 32
    dspark_weights = object()
    supports_stochastic_dspark = True
    devices = (SimpleNamespace(device_kind="cpu"),)

    def __init__(self):
        self.sessions = {}
        self.cached = []
        self.hits = 0
        self.clears = []
        self.sampling = []
        self.prefills = []
        self.plain_flags = []
        self.dspark_steps = 0
        self.tiered_kv = Mock()
        self._async_snapshotter = Mock()
        self._async_turn_parker = Mock()

    def compile_cache_static_params(self):
        return {"kv_mode": "int8", "max_slots": self.max_slots}

    def clear_idle_prefix_cache(self, *, include_tiered_kv=False, clear_autopinned=False):
        assert not self.sessions
        self.clears.append((include_tiered_kv, clear_autopinned))
        self.cached = []

    def prefix_cache_stats(self):
        return {"matched_tokens": self.hits}

    def begin_prefill(self, sid, prompt):
        tokens = list(prompt)
        n = 0
        while n < min(len(tokens), len(self.cached)) and tokens[n] == self.cached[n]:
            n += 1
        self.hits += n
        self.prefills.append((len(tokens), n))
        self.peak_resident = 1
        sess = SimpleNamespace(prefill_pos=n, prefill_tokens=tokens, token_ids=[])
        self.sessions[sid] = sess
        return sess

    def prefill_one_chunk(self, sid, *, temperature, top_p):
        self.sampling.append((temperature, top_p))
        session = self.sessions[sid]
        self.cached = session.prefill_tokens
        remaining = len(self.cached) - session.prefill_pos
        session.prefill_pos = len(self.cached)
        session.token_ids = self.cached
        return remaining, ord("A")

    def decode_step_plain(self, sids, anchors, *, temperatures, top_ps, force_true_plain=False):
        self.plain_flags.append(force_true_plain)
        return [ord("b")] * len(sids)

    def decode_step_dspark(self, sids, anchors, *, temperatures, top_ps):
        self.dspark_steps += 1
        return [[ord("d")]] * len(sids)

    def close_session(self, sid):
        self.sessions.pop(sid, None)


def _runtime():
    config = ServerConfig(model="model-fixture", max_context=8192, advertised_context=8192, max_batch_size=4)
    warmer = SimpleNamespace(
        status=Mock(return_value={"compilation_complete": True}),
        publication_status=Mock(side_effect=[{"pending": 1}, {"pending": 0}]),
        flush_cache_publications=Mock(return_value=True),
    )
    return ServingRuntime(config, DeviceStandIn(), Tokenizer(), None, warmer, {"compiled": 7})


def test_fresh_engine_replays_cold_before_timing_followup_and_attributes_real_sse(tmp_path, monkeypatch):
    trace = _trace(tmp_path, follow={"temperature": .7, "top_p": .9})
    args = _args(tmp_path, bench_traces=[trace], bench_modes=["plain"], bench_batches=[1])
    first = _runtime()
    args.bench_spec = serve.build_matrix_warmup_spec(args, first.config)
    measure = benchmark.measure_wave

    async def interrupt(*a, **kwargs):
        if first.engine.prefills:
            raise Preempted
        return await measure(*a, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "measure_wave", interrupt)
        with pytest.raises(Preempted):
            serve._run_matrix(first, args)
    saved = json.loads(args.bench_out.read_text())
    assert saved["coverage"]["incomplete"] and len(saved["cases"]) == 1
    assert saved["compile_cache"] == {"pending": 1}
    assert saved["warmup"]["warmup_spec"] == args.bench_spec.to_dict()
    assert saved["warmup"]["compilation_complete"] and saved["warmup"]["compiled"] == 7
    assert saved["runtime"]["static_buffer_params"] == first.engine.compile_cache_static_params()
    assert first.engine.sampling == [(0., 1.)]

    async def fail_replay(*a, **kwargs):
        raise RuntimeError("replay interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "measure_wave", fail_replay)
        with pytest.raises(SystemExit, match="1 benchmark waves failed"):
            serve._run_matrix(_runtime(), args)
    failed = json.loads(args.bench_out.read_text())
    assert failed["coverage"]["incomplete"] and failed["coverage"]["failed_cells"] == 1
    assert failed["failures"][0]["phase"] == "followup" and failed["failures"][0]["cold_replay_failed"]

    fresh = _runtime()
    assert serve._run_matrix(fresh, args) == 0
    report = json.loads(args.bench_out.read_text())
    cold, follow = report["cases"]
    assert cold == {**saved["cases"][0], "resumed": True, "replayed_for_followup_kv_warmup": True}
    assert not follow["resumed"] and follow["cold_prefix_replayed"] and follow["cold_replay_wall_s"] > 0
    assert fresh.engine.clears == [(True, True)]
    assert fresh.engine.sampling == [(0., 1.), (.7, .9)]
    assert fresh.engine.prefills[0][1] == 0
    assert follow["requests"][0]["cache_read_input_tokens"] == follow["request_cache_read_tokens"] > 0
    assert follow["request_cache_read_tokens"] == fresh.engine.prefills[1][1] == follow["matched_prefix_tokens"]
    assert [(r["temperature"], r["top_p"], r["sampling_mode"]) for r in report["cases"]] == [
        (0., 1., "greedy"), (.7, .9, "top_p"),
    ]
    for row in report["cases"]:
        assert row["cell_key_fields"]["sampling"] == row["sampling"]
        assert row["cell_key_fields"]["model_revision"] == report["runtime"]["model_revision"]
        assert row["aggregate_wall_output_tok_s"] == row["output_tok_s"] > 0
        assert row["per_stream_wall_output_tok_s"] == [row["requests"][0]["per_stream_wall_tok_s"]]
        assert row["per_stream_decode_tok_s"] == [row["requests"][0]["per_stream_decode_tok_s"]]
        assert row["scheduler_aggregate_decode_tok_s"] == row["decode_tok_s_per_stream"][0] > 0
    assert not report["coverage"]["incomplete"]
    assert report["coverage"]["resumed_cells"] == report["coverage"]["fresh_cells"] == 1
    assert report["compile_cache"] == {"pending": 0}
    fresh.warmer.flush_cache_publications.assert_called_once_with(timeout_s=30.0)
    assert "shared history" not in args.bench_out.read_text()


def test_matrix_cleanup_releases_only_app_resources_and_unregisters_listeners(tmp_path, monkeypatch):
    spool = tmp_path / "spool"
    monkeypatch.setenv("TORAD_TPU_BATCH_SPOOL_DIR", str(spool))
    runtime = _runtime()
    args = _args(tmp_path, bench_batches=[1], bench_traces=[_trace(tmp_path, cold={"temperature": .7})],
                 bench_temperature=.2, bench_top_p=.8)
    before = set(threading.enumerate())
    observed = []
    stops = []
    stop = http_app.LiveTPUv3Scheduler.stop
    build = http_app.build_v3_app

    def track_stop(scheduler, *, timeout):
        stops.append((scheduler, timeout))
        stop(scheduler, timeout=timeout)

    monkeypatch.setattr(http_app.LiveTPUv3Scheduler, "stop", track_stop)

    def track(scheduler, tokenizer, **kwargs):
        assert not kwargs["enable_preemption_watcher"] and not kwargs["enable_offline_batch_spooler"]
        assert not kwargs["own_runtime"]
        app = build(scheduler, tokenizer, **kwargs)
        assert app.state.offline_batch_spooler is None
        app.state.close_app_resources = Mock(wraps=app.state.close_app_resources)
        observed.append((scheduler, app))
        return app

    monkeypatch.setattr(http_app, "build_v3_app", track)
    listeners = {}
    for name in ("register_event_listener", "unregister_event_listener", "register_event_duration_secs_listener",
                 "unregister_event_duration_listener"):
        listeners[name] = Mock(wraps=getattr(jax.monitoring, name))
        monkeypatch.setattr(jax.monitoring, name, listeners[name])
    assert serve._run_matrix(runtime, args) == 0
    assert [(s.prefer_true_plain, s.use_dspark) for s, _ in observed] == [(True, False), (False, True)]
    assert stops == [(s, 30.) for s, _ in observed]
    for scheduler, app in observed:
        app.state.close_app_resources.assert_called_once_with()
        assert not scheduler._thread.is_alive() and not scheduler._detok_thread.is_alive()
    assert not any(t.name == "torad-tpu-gcp-preempt" for t in set(threading.enumerate()) - before)
    assert not (spool / ".spool.lock").exists()
    engine = runtime.engine
    for shared in (engine.tiered_kv, engine._async_snapshotter, engine._async_turn_parker):
        shared.close.assert_not_called()
    assert engine.sampling == [(.2, .8)] * 4
    assert engine.clears == [(True, True)] * 2
    assert engine.plain_flags and all(engine.plain_flags)
    assert engine.dspark_steps > 0
    report = json.loads(args.bench_out.read_text())
    assert all(row["temperature"] == .2 and row["top_p"] == .8 for row in report["cases"])
    assert report["runtime"]["default_bench_temperature"] == 0.
    assert report["runtime"]["default_temperature"] == 1.
    for register, unregister in [("register_event_listener", "unregister_event_listener"),
                                 ("register_event_duration_secs_listener", "unregister_event_duration_listener")]:
        listeners[register].assert_called_once()
        listeners[unregister].assert_called_once_with(listeners[register].call_args.args[0])


def test_all_skipped_still_writes_final_incomplete_report(tmp_path):
    args = _args(tmp_path, bench_traces=[_trace(tmp_path)], bench_batches=[4], bench_no_resume=True)
    with pytest.raises(SystemExit, match="No benchmark workload fits"):
        serve._run_matrix(_runtime(), args)
    report = json.loads(args.bench_out.read_text())
    assert report["coverage"]["incomplete"]
    assert report["coverage"]["completed_cells"] == 0
    assert report["coverage"]["skipped_cells"] == report["coverage"]["planned_cells"] == 4
    assert report["compile_cache"] == {"pending": 0}


@pytest.mark.parametrize("plain,dspark,reason,compared,diff", [
    ([1, 2, 3], [1, 2, 3, 4], None, 3, None),
    ([1, 0, 3], [1, 0, 4], None, 2, None),
    ([1, 2, 3], [1, 2], "premature_truncation", 2, None),
    ([1, 2, 3], [1, 0], "eos_mismatch", 2, 1),
    ([1, 0], [1, 2, 0], "eos_mismatch", 2, 1),
    ([1, 2, 3], [1, 4, 3], "token_mismatch", 3, 1),
])
def test_greedy_parity_requires_agreed_endpoint(plain, dspark, reason, compared, diff):
    result = serve.compare_greedy_parity(plain, dspark, target_tokens=3, stop_token_ids=[0])
    assert result["exact_match"] is (reason is None)
    assert result["mismatch_reason"] == reason and result["first_diff_index"] == diff
    assert result["compared_tokens"] == compared and result["target_tokens"] == 3
    for name, seq in [("plain", plain), ("dspark", dspark)]:
        assert result[f"{name}_stopped_at_eos"] is (0 in seq)
        assert result[f"{name}_tokens"] == (seq.index(0) + 1 if 0 in seq else len(seq))


def test_greedy_parity_ignores_eos_beyond_target():
    result = serve.compare_greedy_parity([1, 2, 3], [1, 2, 3, 0], target_tokens=3, stop_token_ids=(0,))
    assert result["exact_match"] is True
    assert result["compared_tokens"] == 3
    assert not result["dspark_stopped_at_eos"]


@pytest.mark.parametrize("stop_at", [None, 1, 4])
def test_startup_parity_runs_one_token_dspark_steps_to_target_or_eos(stop_at):
    positions = {}

    class Engine:
        dspark_steps = dspark_accepted_total = 0
        dspark_weights = object()
        stop_token_ids = (0,)

        def prefill(self, sid, prompt, temperature):
            positions[sid] = 1
            return 0 if stop_at == 1 else ord("x")

        def _next(self, sid):
            positions[sid] += 1
            return 0 if positions[sid] == stop_at else ord("x")

        def decode_step_plain(self, sids, tokens, *, force_true_plain=False):
            assert force_true_plain
            return [self._next(sids[0])]

        def decode_step_dspark(self, sids, tokens):
            self.dspark_steps += 1
            return [[self._next(sids[0])]]

        def close_session(self, sid):
            pass

    result = serve.run_startup_coherence_and_bench(Engine(), Tokenizer())
    assert positions["spd-plain-1"] == positions["spd-ds-1"] == (stop_at or 50)
    assert result["parity"]["exact_match"]
    assert result["parity"]["compared_tokens"] == (stop_at or 50)
