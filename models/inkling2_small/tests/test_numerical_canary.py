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
    canary = NumericalCanaryV3(lambda *_: next(observations), config=NumericalCanaryConfig())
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
