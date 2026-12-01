"""Public-contract tests for replica availability and speculative load."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
import shutil
from threading import Barrier

import pytest

from models.inkling2_small.serving import request_hedging_circuit_breaker as hedging


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now


def test_only_consecutive_failures_trip_a_replica():
    breaker = hedging.TailLatencyHedgerAndBreakerV3(failure_threshold=2)
    assert breaker.is_replica_available("a")
    assert breaker.record_outcome("a", ok=False).consecutive_failures == 1
    success = breaker.record_outcome("a", ok=True, status_code=429, ttft_ms=200)
    assert success.consecutive_failures == 0
    assert success.p95_ttft_ms == 200

    timeout = breaker.record_outcome("a", ok=True, timed_out=True, ttft_ms=9000)
    assert timeout.state == "closed"
    ejected = breaker.record_outcome("a", ok=True, status_code=503, ttft_ms=9000)
    assert ejected.state == "open"
    assert ejected.total_requests == 4
    assert ejected.total_failures == 3
    assert ejected.ejections == 1
    assert ejected.p95_ttft_ms == 200
    assert not breaker.is_replica_available("a")
    assert breaker.is_replica_available("b")


def test_single_flight_probe_doubles_cooldown_to_cap_and_recovery_resets_it():
    clock = FakeClock()
    breaker = hedging.TailLatencyHedgerAndBreakerV3(
        failure_threshold=1, open_cooldown_s=5, max_open_cooldown_s=12, clock=clock
    )
    opened = breaker.record_outcome("a", ok=False)
    assert opened.open_until == 5
    clock.now = 4.999
    assert not breaker.is_replica_available("a")
    assert breaker.record_outcome("a", ok=True).state == "open"

    clock.now = 5
    start = Barrier(8)

    def try_probe():
        start.wait()
        return breaker.is_replica_available("a")

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(lambda _: try_probe(), range(8))) == 1
    snapshot = breaker.stats()["replicas"]["a"]
    assert snapshot["state"] == "half_open"
    assert snapshot["half_open_in_flight"]
    assert breaker.record_outcome("a", ok=False).open_until == 15

    clock.now = 15
    assert breaker.is_replica_available("a")
    assert breaker.record_outcome("a", ok=False).open_until == 27
    clock.now = 27
    assert breaker.is_replica_available("a")
    recovered = breaker.record_outcome("a", ok=True)
    assert recovered.state == "closed"
    assert recovered.consecutive_failures == 0
    assert recovered.open_until == 0
    assert not recovered.half_open_in_flight
    assert breaker.is_replica_available("a")
    reopened = breaker.record_outcome("a", ok=False)
    assert reopened.open_until == 32
    assert reopened.ejections == 4


@pytest.mark.parametrize(
    ("backup", "options", "reason"),
    [
        ("b", {"first_byte_received": True}, "first_byte_received"),
        ("b", {"is_idempotent_inference": False}, "not_idempotent"),
        (None, {}, "no_backup"),
        ("a", {}, "same_replica"),
    ],
)
def test_ineligible_requests_still_accrue_primary_budget(backup, options, reason):
    breaker = hedging.TailLatencyHedgerAndBreakerV3(max_hedge_fraction=0.25, burst_capacity=2)
    assert breaker.try_fire_scheduled_hedge("b")
    denied = breaker.plan_hedge("a", backup, **options)
    assert not denied.should_hedge
    assert denied.reason == reason
    assert denied.budget_tokens_remaining == 1.25


def test_delay_uses_cold_prior_then_successful_rolling_p95_and_clamps():
    breaker = hedging.TailLatencyHedgerAndBreakerV3(
        min_hedge_delay_ms=100, max_hedge_delay_ms=2000,
        hedge_p95_multiplier=2, ttft_window_size=20,
    )

    def delay():
        decision = breaker.plan_hedge("a", "b")
        assert decision.should_hedge
        return decision.hedge_delay_ms

    assert delay() == 400
    for _ in range(4):
        breaker.record_outcome("a", ok=True, ttft_ms=5000)
    assert delay() == 400
    breaker.record_outcome("a", ok=True, ttft_ms=5000)
    assert delay() == 2000
    for _ in range(20):
        breaker.record_outcome("a", ok=True, ttft_ms=300)
    breaker.record_outcome("a", ok=True, ttft_ms=1500)  # Above the 95th percentile.
    breaker.record_outcome("a", ok=False, ttft_ms=9000)
    breaker.record_outcome("b", ok=True, ttft_ms=9000)
    assert delay() == 600
    for _ in range(20):
        breaker.record_outcome("a", ok=True, ttft_ms=10)
    assert delay() == 100


def test_delayed_hedge_rechecks_first_byte_and_circuit_without_spending_tokens():
    clock = FakeClock()
    breaker = hedging.TailLatencyHedgerAndBreakerV3(
        failure_threshold=1, open_cooldown_s=5, clock=clock
    )
    assert breaker.plan_hedge("a", "b").should_hedge
    breaker.record_outcome("b", ok=False)
    assert not breaker.try_fire_scheduled_hedge("b")
    assert breaker.plan_hedge("a", "b").reason == "backup_unavailable"
    clock.now = 5
    assert breaker.plan_hedge("a", "b").should_hedge
    assert breaker.stats()["replicas"]["b"]["state"] == "open"
    assert not breaker.try_fire_scheduled_hedge("b", first_byte_received=True)
    assert breaker.stats()["budget_tokens_remaining"] == 4
    assert breaker.try_fire_scheduled_hedge("b")
    assert not breaker.try_fire_scheduled_hedge("b")
    assert not breaker.is_replica_available("b")
    assert breaker.stats()["budget_tokens_remaining"] == 3
    assert breaker.record_outcome("b", ok=True).state == "closed"


def test_exhausted_hedge_budget_leaves_an_expired_probe_for_primary_traffic():
    clock = FakeClock()
    breaker = hedging.TailLatencyHedgerAndBreakerV3(
        failure_threshold=1, open_cooldown_s=1, burst_capacity=1, clock=clock,
    )
    assert breaker.try_fire_scheduled_hedge("c")
    breaker.record_outcome("b", ok=False)
    clock.now = 1
    assert breaker.plan_hedge("a", "b").reason == "budget_exhausted"
    assert not breaker.try_fire_scheduled_hedge("b")
    assert breaker.is_replica_available("b")
    assert not breaker.is_replica_available("b")


def test_fleet_shares_one_budget_across_concurrent_backups():
    breaker = hedging.TailLatencyHedgerAndBreakerV3()
    for _ in range(100):
        breaker.plan_hedge("a", "b")
    start = Barrier(8)

    def try_hedge(index):
        start.wait()
        return breaker.try_fire_scheduled_hedge(f"backup-{index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(try_hedge, range(8))) == 4
    snapshot = breaker.stats()
    assert snapshot["hedges_fired"] == 4
    assert snapshot["primary_requests"] == 100
    assert snapshot["budget_tokens_remaining"] == 0
    snapshot["replicas"]["bogus"] = {}
    assert "bogus" not in breaker.stats()["replicas"]


def test_budget_earns_one_hedge_per_twenty_primaries_after_burst():
    bucket = hedging.HedgeBudgetTokenBucketV3(burst_capacity=2)
    assert bucket.try_consume_hedge()
    assert bucket.try_consume_hedge()
    assert not bucket.try_consume_hedge()
    for _ in range(19):
        bucket.on_primary_request()
        assert not bucket.try_consume_hedge()
    bucket.on_primary_request()
    assert bucket.try_consume_hedge()
    assert not bucket.try_consume_hedge()


def test_budget_does_not_round_up_fractional_refills():
    bucket = hedging.HedgeBudgetTokenBucketV3(max_hedge_fraction=0.3333333333333333, burst_capacity=1)
    assert bucket.try_consume_hedge()
    for _ in range(3):
        bucket.on_primary_request()
    assert not bucket.try_consume_hedge()


def test_budget_matches_capacity_and_rate_over_mixed_traffic():
    rng = Random(724)
    bucket = hedging.HedgeBudgetTokenBucketV3(max_hedge_fraction=0.07, burst_capacity=2.25)
    credits = 225  # Hundredths of a token.
    for _ in range(4000):
        if rng.random() < 0.92:
            bucket.on_primary_request()
            credits = min(225, credits + 7)
        else:
            expected = credits >= 100
            assert bucket.try_consume_hedge() == expected
            if expected:
                credits -= 100


def test_zero_hedge_fraction_disables_speculation():
    breaker = hedging.TailLatencyHedgerAndBreakerV3(max_hedge_fraction=0)
    assert not breaker.plan_hedge("a", "b").should_hedge
    assert not breaker.try_fire_scheduled_hedge("b")


def test_translates_with_project_cython_directives(tmp_path):
    cython = pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(hedging.__file__).name
    shutil.copyfile(hedging.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
    print(f"Translated with Cython {cython.__version__}")
