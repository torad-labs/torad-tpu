"""Exercise hardware-weighted quota admission without JAX or TPU hardware."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import multi_tenant_quota_ledger as quota


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def policy(**overrides):
    return replace(
        quota.TenantQuotaPolicyV3(
            window_seconds=10,
            soft_units_per_window=50,
            hard_units_per_window=100,
            burst_credit_max_units=20,
        ),
        **overrides,
    )


def reserve(ledger, units, tenant="alice", **kwargs):
    return ledger.check_and_reserve(
        tenant, estimated_uncached_tokens=units, estimated_decode_tokens=0, **kwargs
    )


def test_weighted_cost_distinguishes_cached_prefill_and_decode():
    assert quota.compute_weighted_tpu_units(100, 200, 10) == 150.0
    assert quota.compute_weighted_tpu_units(0, 0, 0) == 0.0
    assert quota.compute_weighted_tpu_units(100, 200, 10, policy=policy(decode_token_weight=2)) == 130.0
    with pytest.raises(ValueError, match="non-negative"):
        quota.compute_weighted_tpu_units(-1, 0, 0)


def test_soft_quota_downgrades_standard_but_protects_interactive_by_default():
    ledger = quota.TenantCostLedgerV3(
        policy(), tenant_overrides={"no-protection": policy(protect_interactive=False)}
    )
    key, standard = reserve(ledger, 50)
    assert key and standard.allowed and standard.effective_qos_tier == "standard"
    assert standard.estimated_units == standard.window_units_used == 50
    assert standard.status_code == 200 and standard.retry_after_s == 0

    key, softened = reserve(ledger, 1)
    assert key and softened.allowed and softened.downgraded
    assert softened.effective_qos_tier == "background"
    assert softened.reason == "soft_quota_qos_downgrade"
    assert softened.window_units_used == 51

    for requested in ("interactive", "background"):
        key, verdict = reserve(ledger, 1, requested_qos_tier=requested)
        assert key and verdict.allowed and not verdict.downgraded
        assert verdict.effective_qos_tier == requested

    _, verdict = reserve(ledger, 51, "no-protection", requested_qos_tier="interactive")
    assert verdict.effective_qos_tier == "background" and verdict.downgraded


def test_burst_credit_is_spent_only_once_and_never_bypasses_the_ceiling():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(policy(), clock=clock)
    assert reserve(ledger, 110)[1].burst_credit_remaining == 10

    clock.now = 2
    key, last_burst = reserve(ledger, 10)
    assert key and last_burst.window_units_used == 120
    assert last_burst.burst_credit_remaining == 0

    key, rejection = reserve(ledger, 1, requested_qos_tier="interactive")
    assert key is None and not rejection.allowed
    assert rejection.status_code == 429
    assert rejection.retry_after_s == pytest.approx(8)
    assert ledger.tenant_summary("alice")["window_requests"] == 2

    clock.now = 10
    assert reserve(ledger, 1)[1].window_units_used == 11


def test_burst_refills_in_proportion_to_elapsed_time_and_soft_headroom():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(policy(), clock=clock)
    assert reserve(ledger, 120)[1].burst_credit_remaining == 0

    clock.now = 10
    assert reserve(ledger, 25)[1].burst_credit_remaining == 0
    clock.now = 14
    key, rejection = reserve(ledger, 81)
    assert key is None
    assert rejection.burst_credit_remaining == pytest.approx(4)
    assert rejection.retry_after_s == pytest.approx(2)

    clock.now = 16
    key, verdict = reserve(ledger, 81)
    assert key and verdict.allowed and verdict.burst_credit_remaining == pytest.approx(0)


def test_retry_waits_for_enough_expirations_not_just_the_first():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(
        policy(burst_credit_max_units=0, max_requests_per_window=3), clock=clock
    )
    for now, units in [(0, 40), (2, 40), (4, 20)]:
        clock.now = now
        assert reserve(ledger, units)[1].allowed

    clock.now = 5
    assert reserve(ledger, 0)[1].retry_after_s == pytest.approx(5)
    key, verdict = reserve(ledger, 70)
    assert key is None and verdict.retry_after_s == pytest.approx(7)
    assert reserve(ledger, 101)[1].retry_after_s == float("inf")

    clock.now = 12
    assert reserve(ledger, 70)[1].allowed


def test_completion_replaces_estimate_at_original_timestamp_and_attributes_actuals():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(policy(), clock=clock)
    key, _ = reserve(ledger, 80)
    actual = dict(actual_uncached_tokens=12, actual_cached_tokens=20, actual_decode_tokens=2, chip_ms=12.5)

    clock.now = 3
    assert ledger.reconcile_completed("alice", key, **actual) == 21.0
    assert ledger.reconcile_completed("alice", key, **actual) == 21.0
    snapshot = ledger.tenant_summary("alice")
    assert snapshot["window_units_used"] == 21 and snapshot["window_requests"] == 1
    assert {name: snapshot[name] for name in ("uncached_tokens", "cached_tokens", "decode_tokens", "weighted_units", "chip_ms")} == {
        "uncached_tokens": 12, "cached_tokens": 20, "decode_tokens": 2, "weighted_units": 21, "chip_ms": 12.5
    }

    clock.now = 10
    assert ledger.tenant_summary("alice")["window_units_used"] == 0
    for unknown in (key, "never-reserved", None):
        assert ledger.reconcile_completed("alice", unknown, **actual) == 21.0
    snapshot = ledger.tenant_summary("alice")
    assert snapshot["window_units_used"] == 63 and snapshot["window_requests"] == 3
    assert snapshot["weighted_units"] == 84 and snapshot["chip_ms"] == 50


def test_correcting_an_estimate_releases_burst_but_uncovered_actuals_block_new_work():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(policy(), clock=clock)
    first, _ = reserve(ledger, 115)
    actual = dict(actual_uncached_tokens=105, actual_cached_tokens=0, actual_decode_tokens=0)
    assert ledger.reconcile_completed("alice", first, **actual) == 105.0
    assert ledger.tenant_summary("alice")["burst_credit_remaining"] == 15

    second, _ = reserve(ledger, 10)
    assert ledger.reconcile_completed("alice", second, **actual) == 105.0
    assert ledger.tenant_summary("alice")["window_units_used"] == 210
    assert reserve(ledger, 1)[1].retry_after_s == pytest.approx(10)

    clock.now = 10
    key, verdict = reserve(ledger, 100)
    assert key and verdict.allowed and verdict.burst_credit_remaining == 0


def test_tenant_overrides_do_not_charge_other_tenants():
    ledger = quota.TenantCostLedgerV3(policy(), tenant_overrides={"fast": policy(decode_token_weight=2)})
    first, normal = ledger.check_and_reserve("normal", estimated_decode_tokens=20)
    second, fast = ledger.check_and_reserve("fast", estimated_decode_tokens=20)
    assert first and second and first != second
    assert normal.estimated_units == normal.window_units_used == 80
    assert fast.estimated_units == fast.window_units_used == 40

    units = ledger.reconcile_completed(
        "fast", first, actual_uncached_tokens=0, actual_cached_tokens=0, actual_decode_tokens=5
    )
    assert units == 10
    assert ledger.tenant_summary("normal")["window_units_used"] == 80
    assert ledger.tenant_summary("fast")["window_units_used"] == 50


def test_tenant_capacity_never_discards_live_usage_or_unreplenished_burst():
    clock = Clock()
    ledger = quota.TenantCostLedgerV3(policy(), max_tenants=1, clock=clock)
    assert reserve(ledger, 120)[1].allowed
    key, blocked = reserve(ledger, 1, "new")
    assert key is None and blocked.reason == "tenant_capacity"
    assert blocked.retry_after_s == pytest.approx(20)
    clock.now = 10
    assert not reserve(ledger, 1, "new")[1].allowed
    clock.now = 20
    assert reserve(ledger, 1, "new")[1].allowed
    assert ledger.stats()["tenant_count"] == 1


def test_concurrent_admission_never_oversubscribes_request_quota():
    ledger = quota.TenantCostLedgerV3(policy(max_requests_per_window=5), clock=Clock())
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: reserve(ledger, 1), range(64)))
    accepted = {key for key, verdict in results if verdict.allowed}
    assert len(accepted) == 5 and None not in accepted
    assert all(key is None for key, verdict in results if not verdict.allowed)
    assert ledger.tenant_summary("alice")["window_requests"] == 5
    assert ledger.stats()["hard_rejections"] == 59


def test_prometheus_metadata_is_once_per_family_and_tenant_labels_are_escaped():
    ledger = quota.TenantCostLedgerV3(policy(), clock=Clock())
    special = 'foo"\\bar\nbaz'
    for tenant in (special, "other"):
        key, _ = reserve(ledger, 55, tenant)
        reserve(ledger, 66, tenant)
        ledger.reconcile_completed(
            tenant, key, actual_uncached_tokens=55, actual_cached_tokens=0, actual_decode_tokens=0
        )

    metrics = ledger.render_prometheus()
    for suffix in ("weighted_units", "soft_downgrades", "hard_rejections"):
        name = f"inkling_tenant_quota_{suffix}_total"
        assert metrics.count(f"# HELP {name} ") == 1
        assert metrics.count(f"# TYPE {name} counter\n") == 1
        assert f'{name}{{tenant="other"}} ' in metrics
    assert r'inkling_tenant_quota_weighted_units_total{tenant="foo\"\\bar\nbaz"} 55.0' in metrics
    assert ledger.stats()["weighted_units"] == 110.0


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(quota.__file__).name
    shutil.copyfile(quota.__file__, source)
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
