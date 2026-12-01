from concurrent.futures import ThreadPoolExecutor
from math import floor
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import request_deadline_and_timeout_budget as deadline

Propagator = deadline.DeadlineBudgetPropagatorV3
Budget = deadline.RequestDeadlineBudgetV3
Verdict = deadline.PrefillDeadlineVerdictV3


class Clock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now


def test_extraction_uses_case_insensitive_header_precedence_and_units():
    planner = Propagator(clock=Clock(10), network_margin_s=0.125)
    assert planner.extract_budget({
        "X-ToRaD-ReMaInInG-BuDgEt-Ms": "1250.5",
        "X-Stainless-Timeout": "10",
        "X-Request-Timeout-S": "14",
    }) == Budget("torad_budget_ms", 1.2505, 10, 11.2505, 0.125)
    assert planner.extract_budget({
        "X-Stainless-Timeout": "3.5", "x-request-timeout-s": "bad deprecated value",
    }) == Budget("stainless_timeout_s", 3.5, 10, 13.5, 0.125)
    assert planner.extract_budget({"X-REQUEST-TIMEOUT-S": "7"}) == Budget(
        "request_timeout_s", 7, 10, 17, 0.125,
    )
    assert planner.extract_budget({"irrelevant": "123"}).source == "default"
    assert planner.extract_budget({}).initial_budget_s == 600


def test_budget_bounds_do_not_extend_explicit_client_or_forwarded_deadlines():
    clock = Clock()
    planner = Propagator(clock=clock, min_budget_s=0.05, max_budget_s=5)
    assert planner.extract_budget({}).initial_budget_s == 5
    assert planner.extract_budget({"x-request-timeout-s": "9"}).initial_budget_s == 5
    assert planner.extract_budget({"x-stainless-timeout": "0.01"}).initial_budget_s == 0.01
    assert planner.extract_budget({"x-torad-remaining-budget-ms": "7"}).initial_budget_s == 0.007


@pytest.mark.parametrize("header,value", [
    ("x-stainless-timeout", "0"),
    ("x-request-timeout-s", "-0.25"),
    ("x-torad-remaining-budget-ms", "-9"),
])
def test_nonpositive_header_budgets_expire_without_using_a_lower_priority_timeout(header, value):
    clock = Clock(7)
    planner = Propagator(clock=clock)
    budget = planner.extract_budget({header: value})
    assert budget.initial_budget_s == 0 and budget.deadline_at_s == budget.started_at_s == 7
    assert planner.remaining_seconds(budget) == 0
    assert planner.evaluate_prefill_viability(budget, uncached_tokens=0) == Verdict(
        False, 0, 0, "deadline_already_expired", 504,
    )


@pytest.mark.parametrize("value", ["", "NaN", "inf", "-Infinity", "invalid", "2s", "1e500"])
def test_bad_top_priority_timeout_fails_instead_of_falling_back(value):
    planner = Propagator(clock=Clock())
    with pytest.raises(ValueError, match="x-torad-remaining-budget-ms"):
        planner.extract_budget({"x-torad-remaining-budget-ms": value, "x-stainless-timeout": "8"})
    assert planner.stats()["invalid_headers"] == 1


def test_prefill_viability_includes_queue_and_reserves_network_margin():
    clock = Clock(2)
    planner = Propagator(clock=clock, network_margin_s=0.25, safety_factor=0.5)
    budget = planner.extract_budget({"x-stainless-timeout": "1.25"})
    assert planner.remaining_seconds(budget) == 1.25
    args = dict(uncached_tokens=60, queued_prefill_tokens_ahead=140, prefill_tokens_per_s=100)
    assert planner.evaluate_prefill_viability(budget, **args) == Verdict(
        True, 1, 1, "within_deadline_budget", None,
    )
    clock.now += 0.125
    assert planner.evaluate_prefill_viability(budget, **args) == Verdict(
        False, 0.875, 1, "insufficient_budget_for_prefill", 504,
    )
    assert planner.evaluate_prefill_viability(budget, uncached_tokens=0).viable
    clock.now = budget.deadline_at_s - 0.25
    assert planner.evaluate_prefill_viability(budget, uncached_tokens=0).reason == "deadline_already_expired"
    clock.now = budget.deadline_at_s + 1
    assert planner.remaining_seconds(budget) == 0


def test_propagation_floors_remaining_ms_and_survives_unrelated_clock_origins():
    gateway_clock = Clock(10)
    gateway = Propagator(clock=gateway_clock, network_margin_s=0.125)
    request = gateway.extract_budget({"x-stainless-timeout": "3.2509"})
    gateway_clock.now += 1.0
    first_hop = gateway.format_downstream_headers(request)
    assert first_hop == {"X-Torad-Remaining-Budget-Ms": "2125"}
    replica_clock = Clock(80)
    replica = Propagator(clock=replica_clock, network_margin_s=0.125)
    replica_request = replica.extract_budget(first_hop)
    assert replica_request.initial_budget_s == 2.125
    assert replica_request.deadline_at_s == 82.125
    # Forwarded X-Torad-Remaining-Budget-Ms already paid network_margin_s on egress;
    # local prefill viability must not double-subtract network_margin_s.
    replica_clock.now = 82.05
    assert replica.evaluate_prefill_viability(replica_request, uncached_tokens=0).viable
    replica_clock.now = 80.0 + 1.875
    assert replica.format_downstream_headers(replica_request) == {"X-Torad-Remaining-Budget-Ms": "125"}
    replica_clock.now += 1
    assert replica.format_downstream_headers(replica_request) == {"X-Torad-Remaining-Budget-Ms": "0"}
    # Tighter client timeout wins over inflated forwarded header.
    tighter = gateway.extract_budget({"X-Torad-Remaining-Budget-Ms": "50000", "X-Stainless-Timeout": "1.5"})
    assert tighter.source == "stainless_timeout_s" and tighter.initial_budget_s == 1.5
    with pytest.raises(ValueError, match="default_budget_s"):
        Propagator(default_budget_s=0)


def test_propagation_never_rounds_positive_fractional_remainder_up():
    planner = Propagator(clock=Clock(), network_margin_s=0)
    value = planner.extract_budget({"x-request-timeout-s": "0.0009"})
    assert planner.remaining_seconds(value) > 0
    assert planner.format_downstream_headers(value) == {"X-Torad-Remaining-Budget-Ms": "0"}
    assert floor(value.initial_budget_s * 1000) == 0


@pytest.mark.parametrize("opts", [
    {"network_margin_s": -1}, {"min_budget_s": 2, "max_budget_s": 1},
    {"safety_factor": 0}, {"safety_factor": 1.1}, {"max_budget_s": float("inf")},
])
def test_invalid_policy_options_are_rejected(opts):
    with pytest.raises(ValueError):
        Propagator(**opts)


@pytest.mark.parametrize("costs", [
    {"uncached_tokens": -1},
    {"uncached_tokens": 1, "queued_prefill_tokens_ahead": -1},
    {"uncached_tokens": 1, "prefill_tokens_per_s": 0},
    {"uncached_tokens": 1, "prefill_tokens_per_s": float("nan")},
])
def test_invalid_prefill_costs_are_rejected_for_active_deadlines(costs):
    planner = Propagator(clock=Clock())
    with pytest.raises(ValueError):
        planner.evaluate_prefill_viability(planner.extract_budget({}), **costs)


def test_shared_propagator_tracks_only_aggregate_outcomes():
    planner = Propagator(clock=Clock())

    def run(i):
        request = planner.extract_budget({"x-stainless-timeout": "1", "x-tenant-id": f"secret-{i}"})
        return planner.evaluate_prefill_viability(request, uncached_tokens=i).viable

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(run, range(64)))
    stats = planner.stats()
    assert stats["budgets_extracted"] == 64 and stats["prefill_viable"] == 64
    assert stats["sources"]["stainless_timeout_s"] == 64
    assert "secret-" not in repr(stats)
    stats["sources"]["stainless_timeout_s"] = 0
    assert planner.stats()["sources"]["stainless_timeout_s"] == 64


def test_cython_translates_propagator_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(deadline.__file__)
    assert source.read_text().splitlines()[0] == "# cython: annotation_typing=False"
    target = tmp_path / "deadline_budget.c"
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
