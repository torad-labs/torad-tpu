"""Core numerical canary tests; no accelerator is needed."""

import json
import math
import threading
from types import SimpleNamespace

import pytest

from models.inkling2_small.serving.numerical_canary import (
    DEFAULT_CANARY_ENABLED_ENV,
    DEFAULT_CANARY_GOLDEN_ENV,
    DEFAULT_CANARY_INTERVAL_ENV,
    DEFAULT_CANARY_L2_REL_TOL_ENV,
    DEFAULT_CANARY_LOGPROB_TOL_ENV,
    DEFAULT_CANARY_MIN_IDLE_ENV,
    DEFAULT_CANARY_TOP_K_ENV,
    DEFAULT_FALLBACK_PROMPT_TOKENS,
    NumericalCanaryConfig,
    NumericalCanaryFingerprint,
    NumericalCanaryProbeSpec,
    NumericalCanaryV3,
    is_numerical_canary_enabled,
    load_pinned_fingerprint,
    resolve_golden_prompt_tokens,
)


_CANARY_GOOD = ((11, 22, 33), (-0.5, -1.5, -2.5), False, 20.0)


@pytest.mark.parametrize("value", ["0", "FALSE", "No", "oFf"])
def test_numerical_canary_disabled_is_a_healthy_boot_noop(value):
    env = {DEFAULT_CANARY_ENABLED_ENV: value, DEFAULT_CANARY_GOLDEN_ENV: "{bad"}
    canary = NumericalCanaryV3(config=NumericalCanaryConfig.from_env(env))
    result = canary.run_boot_probe()
    canary.start()
    status = canary.status()
    assert result.ok and result.skipped
    assert status["healthy"] and status["boot_checked"] and status["boot_passed"]
    assert not status["periodic_running"]
    assert status["total_probes"] == 0


def test_numerical_canary_defaults_to_on_and_reads_environment_overrides():
    assert is_numerical_canary_enabled({})
    assert is_numerical_canary_enabled({DEFAULT_CANARY_ENABLED_ENV: ""})
    config = NumericalCanaryConfig.from_env({
        DEFAULT_CANARY_INTERVAL_ENV: "0",
        DEFAULT_CANARY_MIN_IDLE_ENV: "12.5",
        DEFAULT_CANARY_TOP_K_ENV: "3",
        DEFAULT_CANARY_LOGPROB_TOL_ENV: "0.1",
        DEFAULT_CANARY_L2_REL_TOL_ENV: "0.2",
        DEFAULT_CANARY_GOLDEN_ENV: "golden.json",
    })
    assert config == NumericalCanaryConfig(
        interval_s=0, min_idle_s=12.5, top_k=3,
        logprob_linf_tol=0.1, logit_l2_rel_tol=0.2, golden_spec="golden.json",
    )


def test_numerical_canary_tokenizes_using_the_serving_chat_template():
    from models.inkling2_small.serving.chat_format import render_inkling2_prompt

    spec = NumericalCanaryProbeSpec(prompt_text="Arithmetic probe")
    rendered = render_inkling2_prompt([{"role": "user", "content": "Arithmetic probe"}])

    class Tokenizer:
        def encode(self, prompt, *, add_special_tokens):
            assert prompt == rendered
            assert add_special_tokens is False
            return SimpleNamespace(ids=[3, 5, 8])

    assert resolve_golden_prompt_tokens(Tokenizer(), spec) == (3, 5, 8)


def test_numerical_canary_supports_a_positional_only_tokenizer_and_falls_back():
    class OldTokenizer:
        def encode(self, prompt, /):
            return ["41", 42]

    assert resolve_golden_prompt_tokens(OldTokenizer()) == (41, 42)
    assert resolve_golden_prompt_tokens(SimpleNamespace(encode=lambda *a, **kw: [])) == (
        DEFAULT_FALLBACK_PROMPT_TOKENS
    )


def test_numerical_canary_captures_boot_once_then_compares_by_token_id():
    observations = iter((_CANARY_GOOD, ((11, 33, 22), (-0.5, -2.5, -1.5), False, 20)))
    times = iter((1.0, 1.125, 2.0, 2.25))

    def probe(tokens, top_k):
        assert tokens == (3, 5) and top_k == 3
        return next(observations)

    canary = NumericalCanaryV3(
        probe, prompt_tokens=(3, 5), config=NumericalCanaryConfig(top_k=3),
        clock_fn=lambda: next(times), wall_clock_fn=lambda: 123.0,
    )
    result = canary.run_boot_probe()
    assert result.ok and result.recorded_baseline
    repeat = canary.run_probe_once()
    assert repeat.ok and not repeat.recorded_baseline
    assert repeat.logprob_linf == 0 and repeat.l2_rel_diff == 0
    assert repeat.latency_ms == 250
    status = canary.status()
    assert status["baseline_source"] == "boot_recorded"
    assert status["baseline_fingerprint"]["top_k_ids"] == [11, 22, 33]
    assert status["prompt_token_count"] == 2
    assert status["total_probes"] == status["passed_probes"] == 2
    assert status["last_top1_token_id"] == 11 and status["last_probe_at"] == 123.0
    json.dumps(status, allow_nan=False)


@pytest.mark.parametrize(
    ("observation", "reason", "drift", "distance"),
    [
        (((22, 11, 33), (-0.5, -1.5, -2.5), False, 20), "top1_mismatch", None, None),
        (((11, 44, 33), (-0.5, -1.5, -2.5), False, 20), "logprob_drift", "logprob_linf", 1),
        (((11, 22, 33), (-0.5, -1.5, -2.5), False, 22), "logit_norm_drift", "l2_rel_diff", 0.1),
    ],
)
def test_numerical_canary_latches_on_fingerprint_drift(observation, reason, drift, distance):
    observations = iter((_CANARY_GOOD, observation))
    canary = NumericalCanaryV3(
        lambda *_: next(observations),
        config=NumericalCanaryConfig(consecutive_drift_failures=1),
    )
    assert canary.run_boot_probe().ok
    result = canary.run_probe_once()
    assert not result.ok and result.reason == reason
    if drift:
        assert getattr(result, drift) == pytest.approx(distance)
    status = canary.status()
    assert not status["healthy"] and status["failure_reason"] == reason
    assert status["failed_probes"] == 1 and status["boot_passed"]


@pytest.mark.parametrize(
    ("observation", "reason"),
    [
        (((11,), (-0.5,), True, 20), "non_finite_logits"),
        (((11,), (-0.5,), False, math.inf), "non_finite_logits"),
        (((11,), (-0.5,), False, -1), "non_finite_logits"),
        (((11,), (math.nan,), False, 20), "non_finite_logits"),
        (((11,), (0.001,), False, 20), "non_finite_logits"),
        (((), (), False, 20), "non_finite_logits"),
        (((11, 22), (-0.5,), False, 20), "non_finite_logits"),
        (((11,), (-0.5,), False, 0), "degenerate_logit_norm"),
        (((11,), (-0.5,), False, 2e6), "degenerate_logit_norm"),
        (((11,), (-1000,), False, 20), "entropy_out_of_bounds"),
    ],
)
def test_numerical_canary_never_records_a_corrupt_boot_baseline(observation, reason):
    canary = NumericalCanaryV3(lambda *_: observation, config=NumericalCanaryConfig())
    result = canary.run_boot_probe()
    assert not result.ok and result.reason == reason
    status = canary.status()
    assert not status["healthy"] and status["boot_passed"] is False
    assert status["baseline_fingerprint"] is None
    json.dumps(status, allow_nan=False)


def test_numerical_canary_bounds_entropy_of_the_normalized_top_k():
    canary = NumericalCanaryV3(
        lambda *_: ((1, 2), (-2, -2), False, 20),
        config=NumericalCanaryConfig(max_entropy=0.5),
    )
    result = canary.run_boot_probe()
    assert result.reason == "entropy_out_of_bounds"
    assert result.entropy == pytest.approx(math.log(2))


def test_numerical_canary_loads_pinned_fingerprints_and_does_not_rebaseline(tmp_path):
    reference = NumericalCanaryV3(lambda *_: _CANARY_GOOD, config=NumericalCanaryConfig())
    assert reference.run_boot_probe().ok
    data = reference.status()["baseline_fingerprint"]
    raw = json.dumps(data)
    path = tmp_path / "golden.json"
    path.write_text(raw, encoding="utf-8")
    fingerprint = NumericalCanaryFingerprint.from_dict(data)

    for value, source in ((raw, "pinned_env"), (str(path), "pinned_file")):
        assert load_pinned_fingerprint(value) == (fingerprint, source)
        pinned = NumericalCanaryV3(
            lambda *_: _CANARY_GOOD, config=NumericalCanaryConfig(golden_spec=value),
        )
        result = pinned.run_boot_probe()
        assert result.ok and not result.recorded_baseline
        assert pinned.status()["baseline_source"] == source

    pinned = NumericalCanaryV3(
        lambda *_: ((11, 22, 33), (-0.5, -1.5, -2.5), False, 40),
        config=NumericalCanaryConfig(golden_spec="{bad"), pinned_fingerprint=fingerprint,
    )
    assert pinned.run_boot_probe().reason == "logit_norm_drift"
    assert pinned.status()["baseline_source"] == "pinned_arg"


@pytest.mark.parametrize("invalid", [
    {"entropy": math.nan}, {"logit_l2_norm": math.inf}, {"top_k_logprobs": [-math.inf]},
    {"top_k_logprobs": []}, {"top_k_ids": []}, {"top_k_ids": [1, 2]},
])
def test_numerical_canary_rejects_malformed_fingerprints(invalid):
    data = {
        "probe_id": "probe", "prompt_sha256": "digest", "top_k_ids": [1],
        "top_k_logprobs": [-0.5], "logit_l2_norm": 3, "entropy": 0,
    }
    with pytest.raises(ValueError):
        NumericalCanaryFingerprint.from_dict(data | invalid)


@pytest.mark.parametrize("golden", ["{broken", "missing-golden.json", "{}"])
def test_numerical_canary_fails_closed_on_broken_pinned_golden(golden):
    def probe(*_):
        pytest.fail("a broken pin must not run the probe or record a replacement")

    canary = NumericalCanaryV3(probe, config=NumericalCanaryConfig(golden_spec=golden))
    result = canary.run_boot_probe()
    assert not result.ok and DEFAULT_CANARY_GOLDEN_ENV in result.detail
    assert not canary.healthy and canary.status()["baseline_fingerprint"] is None


def test_numerical_canary_idle_check_skips_on_both_busy_paths():
    calls = []

    def probe(tokens, *, top_k, skip_if_busy=False):
        calls.append(skip_if_busy)
        return None if skip_if_busy else _CANARY_GOOD

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(), is_idle_fn=lambda: False,
    )
    boot = canary.run_boot_probe()
    assert boot.ok
    assert canary.run_probe_once(check_idle=True).skipped
    canary.set_idle_fn(lambda: True)
    assert canary.run_probe_once(check_idle=True).skipped
    assert calls == [False, True]
    assert canary.status()["skipped_busy_probes"] == 2
    assert canary.status()["total_probes"] == 1
    assert canary.healthy


def test_numerical_canary_can_pass_an_explicit_busy_flag_on_both_paths():
    def probe(tokens, *, top_k, skip_if_busy):
        return None if skip_if_busy else _CANARY_GOOD

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(), is_idle_fn=lambda: True,
    )
    assert canary.run_boot_probe().ok
    assert canary.run_probe_once(check_idle=True).skipped
    assert canary.healthy


def test_numerical_canary_periodic_worker_latches_and_stops_without_self_join():
    notified = threading.Event()
    contexts = []

    def probe(tokens, count, /):
        contexts.append(threading.current_thread())
        return _CANARY_GOOD if len(contexts) == 1 else ((11,), (math.nan,), True, 20)

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(interval_s=0.01), is_idle_fn=lambda: True,
    )

    def on_unhealthy(status):
        assert status["failure_reason"] == "non_finite_logits"
        assert not canary.status()["healthy"]  # Callback is outside the state lock.
        canary.stop()
        notified.set()

    canary.set_on_unhealthy_fn(on_unhealthy)
    assert canary.run_boot_probe().ok
    canary.start()
    canary.start()
    try:
        assert notified.wait(2)
        assert len(contexts) == 2
        assert contexts[1].daemon and contexts[1].name == "torad-tpu-numerical-canary"
    finally:
        canary.stop()
    assert not canary.status()["periodic_running"]


def test_numerical_canary_live_failure_wins_over_an_in_flight_healthy_probe():
    entered = threading.Event()
    release = threading.Event()
    notifications = []

    def probe(*_):
        entered.set()
        assert release.wait(2)
        return _CANARY_GOOD

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(), on_unhealthy_fn=notifications.append,
    )
    results = []
    worker = threading.Thread(target=lambda: results.append(canary.run_boot_probe()), daemon=True)
    worker.start()
    try:
        assert entered.wait(2)
        canary.record_live_nan(source="decode", detail="NaN", session_id="internal-session")
        canary.record_live_nan(source="prefill", detail="Inf")
    finally:
        release.set()
        worker.join(2)

    assert not results[0].ok
    status = canary.status()
    assert not canary.healthy and status["boot_passed"] is False
    assert status["failure_reason"] == "live_nan_inf" and "decode" in status["failure_detail"]
    assert status["live_nan_events"] == 2
    assert status["baseline_fingerprint"] is None
    assert len(notifications) == 1 and not notifications[0]["healthy"]


def test_numerical_canary_probe_exception_is_reported_and_latched(capsys):
    def probe(*_):
        raise RuntimeError("TPU probe failed")

    canary = NumericalCanaryV3(probe, config=NumericalCanaryConfig())
    result = canary.run_boot_probe()
    assert result.reason == "probe_exception"
    assert result.detail == "RuntimeError: TPU probe failed"
    assert "TPU probe failed" in capsys.readouterr().err
    assert not canary.healthy


def _canary_http_scheduler(engine):
    return SimpleNamespace(
        engine=engine, use_dspark=False, _active=[], _prefilling=[], _pending=[],
        _pipeline=SimpleNamespace(has_in_flight=False),
        _preemptor=SimpleNamespace(paused_sessions=()),
        _thread=SimpleNamespace(is_alive=lambda: True),
    )


def _assert_canary_rejects_generation(client):
    body = {
        "model": "test", "max_tokens": 8,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    openai = client.post("/v1/chat/completions", json=body)
    assert openai.status_code == 503
    assert openai.json()["error"]["type"] == "server_error"
    assert openai.json()["error"]["code"] == "numerical_canary_unhealthy"
    anthropic = client.post("/v1/messages", json=body)
    assert anthropic.status_code == 503
    assert anthropic.json()["type"] == "error"
    assert anthropic.json()["error"]["type"] == "overloaded_error"


@pytest.mark.parametrize(("fault", "reason"), [
    ("clean", None),
    ("nan", "non_finite_logits"),
    ("pinned_drift", "logit_norm_drift"),
    ("exception", "probe_exception"),
    ("disabled", None),
    ("legacy", None),
])
def test_gguf_server_runs_numerical_canary_before_listening(
    monkeypatch, tmp_path, capsys, fault, reason,
):
    import sys

    import tokenizers
    from fastapi.testclient import TestClient

    from models.inkling2_small.loader import sharded_checkpoint
    from models.inkling2_small.serving import engine as engine_module
    from models.inkling2_small.serving import http_app, prefill_ici

    events = []
    startup_thread = threading.current_thread()
    monkeypatch.setenv(DEFAULT_CANARY_ENABLED_ENV, "0" if fault == "disabled" else "1")
    monkeypatch.setenv(DEFAULT_CANARY_INTERVAL_ENV, "3600")
    monkeypatch.setenv(DEFAULT_CANARY_TOP_K_ENV, "3")
    monkeypatch.setenv(DEFAULT_CANARY_GOLDEN_ENV, "")
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_DIR", "none")
    monkeypatch.setenv("TORAD_TPU_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setattr(prefill_ici, "ensure_v5p_libtpu_flags", lambda: None)
    monkeypatch.setattr(http_app, "_probe_gcp_preempted_metadata", lambda: None)
    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: True)
    monkeypatch.setattr(
        sharded_checkpoint, "load_sharded_checkpoint",
        lambda *_args, **_kwargs: (None, None, tmp_path / "tokenizer.json", {}),
    )
    tokenizer = SimpleNamespace(
        encode=lambda *_args, **_kwargs: SimpleNamespace(ids=[3, 5, 8]),
        get_vocab=lambda: {},
    )
    monkeypatch.setattr(tokenizers, "Tokenizer", SimpleNamespace(from_file=lambda _: tokenizer))
    system_file = tmp_path / "system.txt"
    system_file.write_text("test system prefix", encoding="utf-8")

    def probe(tokens, *, top_k, skip_if_busy=False):
        assert threading.current_thread() is startup_thread
        assert tokens == (3, 5, 8) and top_k == 3 and not skip_if_busy
        assert callable(engine.nan_hook)
        events.append("boot_probe")
        if fault == "exception":
            raise RuntimeError("test accelerator failure")
        if fault == "nan":
            return (), (), True, math.nan
        if fault == "pinned_drift":
            return (*_CANARY_GOOD[:3], 40.0)
        return _CANARY_GOOD

    if fault == "pinned_drift":
        reference = NumericalCanaryV3(
            lambda *_: _CANARY_GOOD, tokenizer=tokenizer, config=NumericalCanaryConfig(top_k=3),
        )
        assert reference.run_boot_probe().ok
        monkeypatch.setenv(
            DEFAULT_CANARY_GOLDEN_ENV, json.dumps(reference.status()["baseline_fingerprint"]),
        )

    engine = SimpleNamespace(
        num_chips=4,
        devices=[],
        warmup_shapes=lambda **_: events.append("warmup"),
        pin_system_prompt_tokens=lambda *_, **_kw: events.append("pin"),
    )
    if fault != "legacy":
        engine.run_numerical_canary_probe = probe
        engine.set_numerical_canary_hook = lambda hook: setattr(engine, "nan_hook", hook)
    monkeypatch.setattr(engine_module, "LiveTPUv3Engine", lambda *_, **_kw: engine)
    monkeypatch.setattr(
        http_app, "LiveTPUv3Scheduler", lambda eng, *_args, **_kw: _canary_http_scheduler(eng),
    )
    expected_probe = fault not in {"disabled", "legacy"}

    def run_uvicorn(app, **_kwargs):
        assert events == ["warmup", "pin"] + (["boot_probe"] if expected_probe else [])
        events.append("uvicorn")
        with TestClient(app) as client:
            health_response = client.get("/health")
            health = health_response.json()
            metrics = client.get("/metrics").json()
            canary_status = metrics["numerical_canary"]
            assert canary_status["enabled"] is expected_probe
            assert metrics["canary_gate"] == client.get("/internal/canary/status").json()
            assert health["canary_healthy"] is (reason is None)
            if reason is None:
                assert health_response.status_code == 200
                assert health["status"] == "ok"
                assert "numerical_canary" not in health
                if expected_probe:
                    assert canary_status["boot_checked"] and canary_status["boot_passed"]
                    assert canary_status["baseline_source"] == "boot_recorded"
                    assert canary_status["passed_probes"] == 1
                    assert canary_status["periodic_running"]
                else:
                    assert canary_status.get("total_probes", 0) == 0
                    assert not hasattr(engine, "nan_hook")
            else:
                assert health_response.status_code == 503
                assert health["status"] == "unhealthy"
                assert health["numerical_canary"] == canary_status
                assert canary_status["boot_checked"] and not canary_status["boot_passed"]
                assert canary_status["failure_reason"] == reason
                assert not canary_status["periodic_running"]
                _assert_canary_rejects_generation(client)
        if app.state.numerical_canary is not None:
            assert not app.state.numerical_canary.status()["periodic_running"]

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run_uvicorn))
    assert http_app.run_v3_gguf_server(
        model_source=str(tmp_path / "checkpoint"), tokenizer_source=None, dspark_source=None,
        host="127.0.0.1", port=8090, model_id="test", max_context=8192, max_batch_size=4,
        global_kv_pages=32, kv_mode="int8", api_key=None, log_level="info", draft_depth=0,
        system_prefix_file=str(system_file),
    ) == 0
    assert events[-1] == "uvicorn"
    if reason is not None:
        assert reason in capsys.readouterr().err


@pytest.mark.parametrize("min_idle_s", [0.0, 10.0])
def test_http_periodic_probe_skips_scheduler_backlog_and_open_requests(min_idle_s):
    from fastapi.testclient import TestClient

    from models.inkling2_small.serving.http_app import build_v3_app

    now = [0.0]
    observed = []

    def probe(_tokens, *, top_k, skip_if_busy=False):
        observed.append(skip_if_busy)
        return (*_CANARY_GOOD[:3], 40.0) if skip_if_busy else _CANARY_GOOD

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(min_idle_s=min_idle_s, consecutive_drift_failures=1),
    )
    assert canary.run_boot_probe().ok
    scheduler = _canary_http_scheduler(SimpleNamespace(num_chips=4, devices=[]))
    app = build_v3_app(
        scheduler, object(), model_id="test", max_context=8192, clock_fn=lambda: now[0],
        enable_preemption_watcher=False, numerical_canary=canary,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        if min_idle_s:
            now[0] = min_idle_s - 0.1
            assert canary.run_probe_once(check_idle=True).skipped
        now[0] = min_idle_s
        for target, attr, busy_value in (
            (scheduler, "_active", [object()]),
            (scheduler, "_prefilling", [object()]),
            (scheduler, "_pending", [object()]),
            (scheduler._pipeline, "has_in_flight", True),
            (scheduler._preemptor, "paused_sessions", (object(),)),
        ):
            before = getattr(target, attr)
            setattr(target, attr, busy_value)
            assert canary.run_probe_once(check_idle=True).skipped
            setattr(target, attr, before)
        app.state.activity_tracker.enter()
        assert canary.run_probe_once(check_idle=True).skipped
        app.state.activity_tracker.exit()
        assert observed == [False]
        now[0] += min_idle_s
        result = canary.run_probe_once(check_idle=True)
        assert not result.ok and not result.skipped
        assert observed == [False, True]
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["numerical_canary"]["failure_reason"] == "logit_norm_drift"


def test_live_prefill_fault_cordons_http_and_blocks_new_generation():
    import numpy as np
    from fastapi.testclient import TestClient

    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.http_app import build_v3_app

    class EngineBoundary:
        _hold_exec_lock = LiveTPUv3Engine._hold_exec_lock
        set_numerical_canary_hook = LiveTPUv3Engine.set_numerical_canary_hook
        _trip_live_nan_latch = LiveTPUv3Engine._trip_live_nan_latch
        _check_live_prefill_logits = LiveTPUv3Engine._check_live_prefill_logits
        num_chips = 4
        devices = ()
        weights = SimpleNamespace(unpadded_vocab_size=128)

    engine = EngineBoundary()
    engine._exec_lock = threading.RLock()
    engine.live_nan_events = 0
    canary = NumericalCanaryV3(lambda *_: _CANARY_GOOD, config=NumericalCanaryConfig())
    assert canary.run_boot_probe().ok
    app = build_v3_app(
        _canary_http_scheduler(engine), object(), model_id="test", max_context=8192,
        enable_preemption_watcher=False, numerical_canary=canary,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        with pytest.raises(RuntimeError, match="non-finite prefill logits"):
            engine._check_live_prefill_logits(np.array([math.nan]), 11, source="test_prefill")
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["numerical_canary"]["failure_reason"] == "live_nan_inf"
        assert client.get("/metrics").json()["numerical_canary"]["live_nan_events"] == 1
        _assert_canary_rejects_generation(client)


def test_binary_module_manifest_and_lazy_serving_exports_include_canary():
    from models.inkling2_small import serving
    from models.inkling2_small.serving import engine, numerical_canary
    from scripts.build_binary import REPO_ROOT, _collect_module_targets

    targets = {target.dotted_name for target in _collect_module_targets(REPO_ROOT)}
    assert numerical_canary.__name__ in targets
    for symbol in (
        "NumericalCanaryV3", "NumericalCanaryConfig", "NumericalCanaryFingerprint",
        "NumericalCanaryProbeSpec", "NumericalCanaryCheckResult", "is_numerical_canary_enabled",
        "load_pinned_fingerprint", "resolve_golden_prompt_tokens",
    ):
        assert symbol in serving.__all__
        assert getattr(serving, symbol) is getattr(numerical_canary, symbol)
    assert "LIVE_NAN_TOKEN_SENTINEL" in serving.__all__
    assert serving.LIVE_NAN_TOKEN_SENTINEL == engine.LIVE_NAN_TOKEN_SENTINEL


def test_numerical_canary_treats_empty_golden_env_as_unpinned():
    config = NumericalCanaryConfig.from_env({DEFAULT_CANARY_GOLDEN_ENV: ""})
    canary = NumericalCanaryV3(lambda *_: _CANARY_GOOD, config=config)
    boot = canary.run_boot_probe()
    assert boot.ok and boot.recorded_baseline


def test_numerical_canary_idle_probe_supports_keyword_only_top_k():
    def probe(tokens, *, top_k=8):
        assert top_k == 3
        return _CANARY_GOOD

    canary = NumericalCanaryV3(
        probe, config=NumericalCanaryConfig(top_k=3), is_idle_fn=lambda: True,
    )
    assert canary.run_boot_probe().ok
    periodic = canary.run_probe_once(check_idle=True)
    assert periodic.ok and not periodic.skipped


def test_numerical_canary_tolerates_far_tail_bf16_jitter_but_catches_real_drift():
    # Sharp prompt: rank 0 near p=1, ranks 6-8 deep in the far tail (p ~ 1e-8, logprob ~ -18.4).
    sharp_base = ((11, 22, 33, 44), (-0.001, -7.5, -18.4, -19.2), False, 20.0)
    # Normal BF16 ULP jitter in the far tail (~0.15-0.30 absolute, <2% relative) must NOT trip.
    far_tail_jitter = ((11, 22, 33, 55), (-0.002, -7.65, -18.65, -19.5), False, 20.0)
    # Real corruption: far-tail candidate spikes to high probability (delta=16.4, rel=0.89).
    far_tail_spike = ((11, 33, 22, 44), (-0.001, -2.0, -7.5, -19.2), False, 20.0)
    # Real corruption: rank-0 logprob drops materially (raw abs delta=0.25 > 0.15).
    top1_drift = ((11, 22, 33, 44), (-0.251, -7.5, -18.4, -19.2), False, 20.0)

    seq = iter((sharp_base, far_tail_jitter, far_tail_spike))
    canary = NumericalCanaryV3(lambda *_: next(seq), config=NumericalCanaryConfig(top_k=4))
    assert canary.run_boot_probe().ok
    jitter_res = canary.run_probe_once()
    assert jitter_res.ok and jitter_res.logprob_linf < 0.05
    spike_res = canary.run_probe_once()
    assert not spike_res.ok and spike_res.reason == "logprob_drift"

    seq2 = iter((sharp_base, top1_drift))
    canary2 = NumericalCanaryV3(lambda *_: next(seq2), config=NumericalCanaryConfig(top_k=4))
    assert canary2.run_boot_probe().ok
    top1_res = canary2.run_probe_once()
    assert not top1_res.ok and top1_res.reason == "logprob_drift"


def test_numerical_canary_requires_consecutive_periodic_drift_failures_but_latches_hard_faults_once():
    drift = ((11, 22, 33), (-0.5, -1.5, -2.5), False, 24.0)
    seq = iter((_CANARY_GOOD, drift, _CANARY_GOOD, drift, drift))
    canary = NumericalCanaryV3(lambda *_: next(seq), config=NumericalCanaryConfig())
    assert canary.run_boot_probe().ok
    # Single transient drift does not latch 503 and resets on next clean probe.
    r1 = canary.run_probe_once()
    assert not r1.ok and r1.reason == "logit_norm_drift"
    assert canary.healthy and canary.status()["consecutive_drift_failures"] == 1
    assert canary.run_probe_once().ok
    assert canary.healthy and canary.status()["consecutive_drift_failures"] == 0
    # Two consecutive drift probes latch unhealthy.
    assert not canary.run_probe_once().ok and canary.healthy
    assert not canary.run_probe_once().ok and not canary.healthy
    assert canary.status()["failure_reason"] == "logit_norm_drift"

    # Hard faults (top1_mismatch) still latch on strike 1.
    top1_flip = ((22, 11, 33), (-0.5, -1.5, -2.5), False, 20.0)
    seq_hard = iter((_CANARY_GOOD, top1_flip))
    hard = NumericalCanaryV3(lambda *_: next(seq_hard), config=NumericalCanaryConfig())
    assert hard.run_boot_probe().ok
    assert not hard.run_probe_once().ok and not hard.healthy
    assert hard.status()["failure_reason"] == "top1_mismatch"
