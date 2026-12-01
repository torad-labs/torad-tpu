from dataclasses import FrozenInstanceError, replace
from math import isinf
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import pytest

from models.inkling2_small.serving import fleet_capacity_replay_simulator as replay


def _cfg(**changes):
    return replace(replay.FleetTopologyConfigV3(
        "plain", anchor_replicas=1, spot_replicas=0, max_batch_size=4,
        hbm_kv_pages_per_replica=16, page_size=4, prefill_toks_per_ms=1,
        draft_depth=0, plain_step_ms_b1=2, plain_step_ms_slope_per_slot=1,
        anchor_hourly_usd=3.6, spot_hourly_usd=1.8,
    ), **changes)


def _request(at, key="", prompt=0, cached=0, output=1, tenant="tenant"):
    return replay.SimulatedRequestSpec(at, tenant, key, prompt, cached, output)


def test_cold_prefill_emits_first_token_and_counts_completion_and_cost():
    config = _cfg()
    report = replay.DiscreteEventFleetSimulatorV3(ttft_slo_ms=4, itl_slo_ms=2).simulate(
        config, [_request(10, "prefix", prompt=4, cached=4, output=3)],
    )
    # Prefill emits at t=14, then decode steps emit at t=16 and 18.
    assert report.completed_requests == 1
    assert report.ttft_p50_ms == report.ttft_p95_ms == 4
    assert report.max_itl_p95_ms == 2
    assert report.slo_attainment_ratio == 1
    assert report.raw_output_tokens_per_sec == report.goodput_tokens_per_sec == 375
    assert report.cost_per_million_goodput_tokens_usd == pytest.approx(8 / 3)
    assert report.hourly_fleet_cost_usd == 3.6
    assert report.prefix_affinity_hit_rate == 0
    with pytest.raises(FrozenInstanceError):
        report.completed_requests = 0


def test_sticky_routes_reuse_only_materialized_prefix_tokens_across_tenants():
    simulator = replay.DiscreteEventFleetSimulatorV3()
    trace = [
        _request(0, "shared", prompt=4, output=1),
        _request(20, "shared", prompt=8, cached=8, output=1, tenant="other"),
        _request(40, "shared", prompt=8, cached=8, output=1),
    ]
    report = simulator.simulate(_cfg(spot_replicas=2), trace)
    # The second turn can reuse only 4 existing tokens, then grows the entry.
    # The fully cached third turn takes one decode step to emit the first token.
    assert report.ttft_p50_ms == report.ttft_p95_ms == 4
    assert report.prefix_affinity_hit_rate == pytest.approx(2 / 3)
    assert report.hourly_fleet_cost_usd == pytest.approx(7.2)


def test_hbm_lru_evicts_cold_prefixes_but_keeps_a_recently_reused_prefix():
    trace = [_request(at, key, prompt=4, cached=4) for at, key in
             enumerate(("a", "b", "a", "c", "a", "b"))]
    trace = [replace(item, arrival_ms=item.arrival_ms * 20) for item in trace]
    simulator = replay.DiscreteEventFleetSimulatorV3()
    tight = simulator.simulate(_cfg(hbm_kv_pages_per_replica=3), trace)
    roomy = simulator.simulate(_cfg(hbm_kv_pages_per_replica=4), trace)

    # Cache misses need two pages while active. 'a' stays warm after its hit;
    # adding 'c' evicts 'b' under the tight topology.
    assert tight.prefix_affinity_hit_rate == pytest.approx(2 / 6)
    assert roomy.prefix_affinity_hit_rate == pytest.approx(3 / 6)


def test_active_requests_share_aligned_prefix_pages_without_oversubscribing_hbm():
    simulator = replay.DiscreteEventFleetSimulatorV3()
    trace = [
        _request(0, "shared", prompt=4, cached=4, output=1),
        _request(20, "shared", prompt=4, cached=4, output=2),
        _request(20, "shared", prompt=4, cached=4, output=2),
    ]
    report = simulator.simulate(_cfg(hbm_kv_pages_per_replica=3), trace)
    assert report.completed_requests == 3
    assert report.prefix_affinity_hit_rate == pytest.approx(2 / 3)
    assert report.ttft_p50_ms == 3
    assert report.max_itl_p95_ms == 3


def test_hbm_and_slot_capacity_queue_requests_and_impossible_work_is_not_goodput():
    simulator = replay.DiscreteEventFleetSimulatorV3(ttft_slo_ms=2)
    requests = [_request(0, output=2), _request(0, output=2), _request(10, prompt=20)]
    memory_limited = simulator.simulate(_cfg(hbm_kv_pages_per_replica=1), requests)
    slot_limited = simulator.simulate(_cfg(max_batch_size=1), requests[:2])

    # Both layouts serialize the two possible requests: first TTFT=2,
    # second TTFT=6. The impossible request counts against attainment.
    assert memory_limited.completed_requests == 2
    assert memory_limited.ttft_p50_ms == slot_limited.ttft_p50_ms == 4
    assert memory_limited.slo_attainment_ratio == pytest.approx(1 / 3)
    assert slot_limited.slo_attainment_ratio == 0.5
    assert memory_limited.raw_output_tokens_per_sec == 400
    assert memory_limited.goodput_tokens_per_sec == 200


def test_interleaving_prefill_in_bounded_chunks_increases_actual_decode_gap():
    sim = replay.DiscreteEventFleetSimulatorV3(prefill_chunk_budget=2, decode_steps_per_prefill=2)
    # 'a' decodes at t=2,4; first chunk runs until t=6; decodes resume at
    # t=8,10; final chunk is t=10..12, when 'b' gets its first token.
    report = sim.simulate(_cfg(), [_request(0, output=7), _request(0, "b", prompt=4)])
    assert report.ttft_p50_ms == 7
    assert report.ttft_p95_ms == pytest.approx(11.5)
    assert report.max_itl_p95_ms == pytest.approx(3.8)


def test_arrival_inside_decode_step_joins_next_batch_without_preempting():
    sim = replay.DiscreteEventFleetSimulatorV3()
    report = sim.simulate(_cfg(), [_request(0, output=3), _request(3, output=2)])
    # First request emits at 2,4,7. Second arrives at 3, joins the next step
    # at t=4, gets its first token at 7, and finishes at 9.
    assert report.ttft_p50_ms == 3
    assert report.ttft_p95_ms == pytest.approx(3.9)
    assert report.max_itl_p95_ms == pytest.approx(2.95)
    assert report.raw_output_tokens_per_sec == pytest.approx(5_000 / 9)


def test_draft_depth_uses_fractional_throughput_but_itl_measures_real_burst_gap():
    sim = replay.DiscreteEventFleetSimulatorV3()
    spec = [_request(0, output=16)]
    dspark = sim.simulate(_cfg(draft_depth=7, dspark_cost_multiplier=1.5), spec)
    small_depth = sim.simulate(_cfg(draft_depth=1, dspark_cost_multiplier=1.5), spec)
    plain = sim.simulate(_cfg(), spec)
    assert dspark.ttft_p95_ms == dspark.max_itl_p95_ms == 3
    assert dspark.raw_output_tokens_per_sec == pytest.approx(16_000 / 15)
    assert small_depth.raw_output_tokens_per_sec == pytest.approx(16_000 / 24)
    assert plain.raw_output_tokens_per_sec == 500
    # Draft tokens within a step do not hide the wall-clock gap between bursts.
    constrained = replay.DiscreteEventFleetSimulatorV3(itl_slo_ms=2.5).simulate(
        _cfg(draft_depth=7, dspark_cost_multiplier=1.5), spec,
    )
    assert constrained.goodput_tokens_per_sec == 0
    assert isinf(constrained.cost_per_million_goodput_tokens_usd)


def test_empty_trace_and_invalid_inputs_do_not_create_capacity_or_work():
    simulator = replay.DiscreteEventFleetSimulatorV3()
    empty = simulator.simulate(_cfg(), [])
    assert empty.completed_requests == empty.goodput_tokens_per_sec == empty.ttft_p95_ms == 0
    assert isinf(empty.cost_per_million_goodput_tokens_usd)

    with pytest.raises(ValueError, match="replica"):
        simulator.simulate(_cfg(anchor_replicas=0), [])
    with pytest.raises(ValueError, match="cached_prefix"):
        simulator.simulate(_cfg(), [_request(0, prompt=7, cached=8)])
    with pytest.raises(ValueError, match="arrival"):
        simulator.simulate(_cfg(), [_request(float("nan"))])


def test_ranking_gates_on_slo_then_uses_cost_or_attainment():
    sim = replay.DiscreteEventFleetSimulatorV3(ttft_slo_ms=2)
    trace = [_request(0, output=1), _request(0, output=1)]
    expensive = _cfg(name="anchor", plain_step_ms_slope_per_slot=0)
    cheap = _cfg(name="spot|only", anchor_replicas=0, spot_replicas=1, plain_step_ms_slope_per_slot=0)
    half = _cfg(name="half", max_batch_size=1)
    none = _cfg(name="none")
    reports = sim.rank_configurations([none, expensive, half, cheap], trace)
    assert [r.config_name for r in reports] == ["spot|only", "anchor", "half", "none"]
    assert [r.slo_attainment_ratio for r in reports] == [1, 1, 0.5, 0]
    markdown = replay.format_simulation_comparison_markdown(reports)
    assert "Goodput" in markdown and "TTFT p95" in markdown
    assert "spot\\|only" in markdown and "100.0%" in markdown


def test_seedless_large_trace_is_deterministic_and_stays_under_150ms():
    trace = [_request((i * 13) % 2399, f"prefix-{i % 48}", prompt=8192 + i % 107,
                      cached=4096, output=192 + i % 97, tenant=f"tenant-{i % 11}") for i in range(480)]
    simulator = replay.DiscreteEventFleetSimulatorV3()
    config = replay.FleetTopologyConfigV3("hybrid", hbm_kv_pages_per_replica=2400)
    start = perf_counter()
    first = simulator.simulate(config, trace)
    elapsed = perf_counter() - start
    assert first.completed_requests == len(trace)
    assert first == simulator.simulate(config, trace)
    assert elapsed < 0.150, f"480-request replay took {elapsed * 1000:.1f} ms"


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "fleet_capacity_replay_simulator.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(replay.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
