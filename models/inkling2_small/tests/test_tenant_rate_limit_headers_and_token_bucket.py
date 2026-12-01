from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import tenant_rate_limit_headers_and_token_bucket as limits

Quota = limits.TenantRateLimitQuotaV3
Limiter = limits.MultiDimensionalRateLimiterV3


class Clock:
    value = 0.0

    def __call__(self):
        return self.value


def limiter(quota, **kwargs):
    return Limiter(default_quotas={"interactive": quota}, **kwargs)


def reserve(throttle, tenant="tenant", *, cold=0, cached=0, output=0, **kwargs):
    return throttle.check_and_reserve(
        tenant, uncached_input_tokens=cold, cached_input_tokens=cached,
        reserved_output_tokens=output, **kwargs,
    )


def test_cache_aware_charge_and_continuous_bucket_resets():
    throttle = limiter(Quota(60, 120, 60, cached_input_weight=0.25), clock=Clock())
    decision = reserve(throttle, cold=20, cached=40, output=10)
    assert decision.allowed and decision.reservation_id
    assert decision.limiting_dimension is None and decision.retry_after_s == 0
    assert decision.charged_input_tokens == 30 and decision.reserved_output_tokens == 10
    assert (decision.remaining_requests, decision.remaining_input_tokens, decision.remaining_output_tokens) == (59, 90, 50)
    assert (decision.reset_requests_s, decision.reset_input_tokens_s, decision.reset_output_tokens_s) == (1, 15, 10)


def test_all_or_nothing_denial_and_retry_reflect_the_slowest_bucket():
    clock = Clock()
    throttle = limiter(Quota(60, 60, 60), clock=clock)
    assert reserve(throttle, cold=50, output=55).allowed
    denied = reserve(throttle, cold=20, output=25)
    assert not denied.allowed and denied.reservation_id is None
    assert denied.limiting_dimension == "output_tokens" and denied.retry_after_s == 20
    assert (denied.remaining_requests, denied.remaining_input_tokens, denied.remaining_output_tokens) == (59, 10, 5)
    clock.value = 19.75
    assert reserve(throttle, cold=20, output=25).retry_after_s == 0.25
    clock.value = 20
    after = reserve(throttle, cold=20, output=25)
    assert after.allowed and after.remaining_output_tokens == 0 and after.remaining_input_tokens == 10


def test_ties_are_deterministic_and_oversized_requests_have_finite_rejection():
    throttle = limiter(Quota(1, 1, 1), clock=Clock())
    assert reserve(throttle, cold=1, output=1).allowed
    tied = reserve(throttle, cold=1, output=1)
    assert not tied.allowed and tied.limiting_dimension == "requests" and tied.retry_after_s == 60
    impossible = reserve(throttle, "oversized", cold=2, output=3)
    assert not impossible.allowed and impossible.limiting_dimension == "input_tokens"
    assert isfinite(impossible.retry_after_s) and impossible.retry_after_s == 60
    assert throttle.stats()["tenant_count"] == 1


def test_burst_uses_capacity_multiplier_without_changing_refill_rate():
    clock = Clock()
    throttle = limiter(Quota(2, 20, 20, burst_multiplier=2.0), clock=clock)
    decision = reserve(throttle, cold=30)
    assert decision.allowed and decision.limit_input_tokens == 20 and decision.remaining_input_tokens == 10
    denied = reserve(throttle, cold=20)
    assert not denied.allowed and denied.retry_after_s == pytest.approx(30.0)
    clock.value = denied.retry_after_s
    assert reserve(throttle, cold=20).allowed


def test_reconcile_refunds_once_and_bounds_output_debt():
    clock = Clock()
    throttle = limiter(Quota(60, 60, 60), clock=clock)
    booked = reserve(throttle, output=40)
    assert throttle.reconcile_completion(booked.reservation_id, actual_output_tokens=25)
    assert not throttle.reconcile_completion(booked.reservation_id, actual_output_tokens=0)
    observed = reserve(throttle)
    assert observed.remaining_output_tokens == 35

    assert throttle.reconcile_completion(observed.reservation_id, actual_output_tokens=1000)
    denied = reserve(throttle, output=1)
    assert denied.limiting_dimension == "output_tokens"
    assert denied.remaining_output_tokens == 0 and denied.retry_after_s == 61
    assert denied.reset_output_tokens_s == 120
    clock.value = 61
    assert reserve(throttle, output=1).allowed


def test_reservation_capacity_rejects_without_charging_and_expiry_does_not_refund():
    clock = Clock()
    throttle = limiter(Quota(60, 60, 60), clock=clock, max_reservations=1, reservation_ttl_s=3)
    first = reserve(throttle, output=20)
    denied = reserve(throttle, output=5)
    assert not denied.allowed and denied.limiting_dimension == "requests" and denied.retry_after_s == 3
    assert denied.remaining_output_tokens == 40 and denied.remaining_requests == 59
    clock.value = 3
    assert not throttle.reconcile_completion(first.reservation_id, actual_output_tokens=0)
    next_decision = reserve(throttle, output=5)
    assert next_decision.allowed and next_decision.remaining_output_tokens == 38
    assert throttle.stats()["expired_reservations"] == 1


def test_lru_reuses_only_fully_refilled_states_without_live_reservations():
    clock = Clock()
    throttle = limiter(Quota(60, 60, 60), clock=clock, max_tenants=2, reservation_ttl_s=10)
    a = reserve(throttle, "tenant-a")
    b = reserve(throttle, "tenant-b")
    clock.value = 0.25
    assert throttle.reconcile_completion(b.reservation_id, actual_output_tokens=0)
    denied = reserve(throttle, "tenant-c")
    assert not denied.allowed and denied.retry_after_s == pytest.approx(0.75)
    clock.value = 1
    assert reserve(throttle, "tenant-c").allowed
    assert throttle.reconcile_completion(a.reservation_id, actual_output_tokens=1)
    assert throttle.stats()["tenant_count"] == 2 and throttle.stats()["tenant_evictions"] == 1
    assert "tenant-a" not in str(throttle.stats()) and "tenant-c" not in str(throttle.stats())


def test_tier_configuration_and_tenant_override_do_not_forgive_spend():
    clock = Clock()
    throttle = Limiter(
        default_quotas={"interactive": Quota(10, 100, 100), "background": Quota(5, 40, 40)},
        clock=clock,
    )
    assert reserve(throttle, cold=30).allowed
    assert not throttle.has_override("tenant")
    lowered = reserve(throttle, cold=0, qos_tier="background")
    assert lowered.allowed and lowered.limit_input_tokens == lowered.remaining_input_tokens == 40
    throttle.set_tenant_quota("tenant", Quota(7, 35, 35))
    assert throttle.has_override("tenant")
    overridden = reserve(throttle, cold=6, qos_tier="interactive")
    assert not overridden.allowed and overridden.remaining_input_tokens == 5
    independent = reserve(throttle, "other", cold=11, qos_tier="background")
    assert independent.allowed and independent.limit_input_tokens == 40


def test_lowering_the_output_quota_does_not_mint_credit_on_tier_change_or_reconcile():
    clock = Clock()
    throttle = Limiter(
        default_quotas={"interactive": Quota(60, 60, 60), "background": Quota(60, 60, 10)},
        clock=clock,
    )
    booked = reserve(throttle, output=54)
    throttle.set_tenant_quota("tenant", Quota(60, 60, 10))
    assert not reserve(throttle, output=0, qos_tier="background").allowed
    assert throttle.reconcile_completion(booked.reservation_id, actual_output_tokens=70)
    throttle.set_tenant_quota("tenant", Quota(60, 60, 60))
    denied = reserve(throttle, output=7)
    assert not denied.allowed and denied.limiting_dimension == "output_tokens"
    assert denied.remaining_output_tokens == 6 and denied.retry_after_s == 1
    clock.value = 1
    assert reserve(throttle, output=7).allowed


def test_openai_and_anthropic_headers_have_correct_resets_and_retry_after():
    monotonic = Clock()
    throttle = limiter(
        Quota(48, 120, 60), clock=monotonic, wall_clock=lambda: 1_700_000_000.0,
    )
    accepted = reserve(throttle, cold=2, output=4)
    assert throttle.format_openai_headers(accepted) == {
        "x-ratelimit-limit-requests": "48",
        "x-ratelimit-limit-tokens": "180",
        "x-ratelimit-remaining-requests": "47",
        "x-ratelimit-remaining-tokens": "174",
        "x-ratelimit-reset-requests": "1.25s",
        "x-ratelimit-reset-tokens": "4s",
    }
    anthropic = throttle.format_anthropic_headers(accepted)
    assert anthropic["anthropic-ratelimit-requests-reset"] == "2023-11-14T22:13:21.250000Z"
    assert anthropic["anthropic-ratelimit-input-tokens-remaining"] == "118"
    assert anthropic["anthropic-ratelimit-output-tokens-remaining"] == "56"
    assert anthropic["anthropic-ratelimit-tokens-remaining"] == "174"
    assert anthropic["anthropic-ratelimit-tokens-reset"] == "2023-11-14T22:13:24Z"
    assert throttle.format_anthropic_headers(accepted, now_epoch_s=0)["anthropic-ratelimit-tokens-reset"] == "1970-01-01T00:00:04Z"
    denied = reserve(throttle, output=59)
    assert throttle.format_openai_headers(denied)["Retry-After"] == "3"
    assert throttle.format_anthropic_headers(denied)["retry-after"] == "3"


def test_concurrent_admission_has_no_double_spending_and_stats_are_detached():
    throttle = limiter(Quota(12, 100, 100), clock=Clock())
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: reserve(throttle), range(48)))
    allowed = [item for item in results if item.allowed]
    assert len(allowed) == len({item.reservation_id for item in allowed}) == 12
    stats = throttle.stats()
    assert stats["active_reservations"] == 12
    assert stats["allowed"] == 12 and stats["denied"] == 36
    stats["allowed"] = 0
    assert throttle.stats()["allowed"] == 12


def test_cython_translates_rate_limiter_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(limits.__file__)
    assert source.read_text().splitlines()[0] == "# cython: annotation_typing=False"
    target = tmp_path / "tenant_limiter.c"
    subprocess.run(
        [
            sys.executable, "-m", "cython", "-3", "-X",
            "annotation_typing=False,binding=True,embedsignature=False",
            "-o", str(target), str(source),
        ],
        check=True, capture_output=True, text=True,
    )
    with target.open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()


def test_http_endpoints_emit_ratelimit_headers_and_429_when_tenant_quota_set():
    import queue as std_queue
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from models.inkling2_small.serving.http_app import build_v3_app
    from models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket import TenantRateLimitQuotaV3

    def fake_submit(prompt_tokens, **_kwargs):
        q: std_queue.Queue = std_queue.Queue()
        q.put({"content": "ok"})
        q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 1})
        q.put(None)
        return "req_rl", q

    fake_sched = SimpleNamespace(
        engine=SimpleNamespace(devices=[], max_slots=8, global_kv_pages=1280, dspark_weights=None),
        use_dspark=False, _active={}, _prefilling={}, _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True), submit=fake_submit,
    )
    fake_tok = SimpleNamespace(
        get_vocab_size=lambda: 201_088,
        encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[1, 2, 3]),
    )
    app = build_v3_app(fake_sched, fake_tok, model_id="inkling-v3", max_context=8192)
    app.state.rate_limiter.set_tenant_quota("limited-tenant", TenantRateLimitQuotaV3(rpm=1, itpm=10_000, otpm=10_000))
    with TestClient(app) as client:
        ok = client.post(
            "/v1/chat/completions",
            headers={"X-Tenant-ID": "limited-tenant"},
            json={"messages": [{"role": "user", "content": "first"}], "max_tokens": 8},
        )
        assert ok.status_code == 200
        assert ok.headers["x-ratelimit-limit-requests"] == "1"
        assert ok.headers["x-ratelimit-remaining-requests"] == "0"

        throttled = client.post(
            "/v1/chat/completions",
            headers={"X-Tenant-ID": "limited-tenant"},
            json={"messages": [{"role": "user", "content": "second"}], "max_tokens": 8},
        )
        assert throttled.status_code == 429
        assert int(throttled.headers["retry-after"]) >= 1
        assert throttled.json()["error"]["type"] == "rate_limit_error"


def test_default_tiers_keep_independent_refill_rates_after_oversized_denial():
    clock = Clock()
    throttle = Limiter(default_quotas={
        "background": Quota(6, 60, 60), "critical": Quota(48, 480, 480),
    }, clock=clock)
    assert reserve(throttle, cold=60, qos_tier="background").allowed
    assert not reserve(throttle, cold=481, qos_tier="critical").allowed
    assert throttle.stats()["tenant_count"] == 1
    clock.value = 1
    assert not reserve(throttle, cold=2, qos_tier="background").allowed
    assert reserve(throttle, cold=60, qos_tier="critical").allowed
