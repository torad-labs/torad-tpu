from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import fleet_capacity_cli_runner as capacity
from models.inkling2_small.serving.fleet_capacity_replay_simulator import (
    DiscreteEventFleetSimulatorV3, SimulatedRequestSpec, format_simulation_comparison_markdown,
)


_KIB = 1024


@pytest.mark.parametrize("preset", ("coding-swarm-16", "mixed-interactive-64", "rag-250k-burst"))
def test_presets_are_seeded_monotone_and_bounded_by_the_time_window(preset):
    assert preset in capacity.WORKLOAD_PRESETS
    first = capacity.build_preset_trace(preset, seed=7, duration_s=20)
    assert first and first == capacity.build_preset_trace(preset, seed=7, duration_s=20)
    assert first != capacity.build_preset_trace(preset, seed=8, duration_s=20)
    assert all(isinstance(row, SimulatedRequestSpec) and 0 <= row.arrival_ms < 20_000 for row in first)
    assert [row.arrival_ms for row in first] == sorted(row.arrival_ms for row in first)
    assert all(0 <= row.cached_prefix_tokens <= row.prompt_tokens for row in first)


def test_coding_swarm_has_sixteen_sessions_with_repeatable_repo_prefixes():
    trace = capacity.build_preset_trace("coding-swarm-16", seed=42)
    by_agent = defaultdict(list)
    by_prefix = defaultdict(set)
    for row in trace:
        by_agent[row.tenant_id].append(row)
        by_prefix[row.prefix_key].add(row.tenant_id)
        assert 16 * _KIB <= row.prompt_tokens <= 96 * _KIB
        assert 128 <= row.output_tokens <= 384
    assert len(by_agent) == 16
    assert any(len(agents) > 1 for agents in by_prefix.values())
    for turns in by_agent.values():
        assert len(turns) > 1
        assert turns[0].arrival_ms < 1_000 and turns[0].cached_prefix_tokens == 0
        assert len({row.prefix_key for row in turns}) == 1
        assert all(row.cached_prefix_tokens >= 0.8 * row.prompt_tokens for row in turns[1:])


def test_mixed_interactive_uses_sixty_four_tenants_and_jittered_arrivals():
    trace = capacity.build_preset_trace("mixed-interactive-64", seed=42)
    assert len({row.tenant_id for row in trace}) == 64
    assert len(trace) > 64
    assert all(2 * _KIB <= row.prompt_tokens <= 32 * _KIB and 64 <= row.output_tokens <= 256 for row in trace)
    assert len({round(row.arrival_ms) for row in trace}) > 64
    assert any(row.cached_prefix_tokens > 0 for row in trace)


def test_rag_bursts_stress_far_kv_with_mostly_cold_documents():
    trace = capacity.build_preset_trace("rag-250k-burst", seed=42)
    assert all(64 * _KIB <= row.prompt_tokens <= 192 * _KIB for row in trace)
    arrivals = [row.arrival_ms for row in trace]
    assert max(b - a for a, b in zip(arrivals, arrivals[1:])) > 2_000
    assert sum(row.cached_prefix_tokens > 0 for row in trace) < len(trace) / 2
    assert len({row.tenant_id for row in trace}) > 1


@pytest.mark.parametrize("duration", [0, -1, float("inf"), float("nan")])
def test_preset_duration_must_be_positive_and_finite(duration):
    with pytest.raises(ValueError, match="duration"):
        capacity.build_preset_trace("coding-swarm-16", duration_s=duration)


def test_unknown_preset_names_report_choices():
    with pytest.raises(ValueError, match="coding-swarm-16"):
        capacity.build_preset_trace("missing-preset")


_ROW = {
    "arrival_ms": 12.5, "tenant_id": "tenant-1", "prefix_key": "repo",
    "prompt_tokens": 64, "cached_prefix_tokens": 32, "output_tokens": 20,
}


def test_jsonl_text_and_path_are_explicit_and_preserve_wire_order(tmp_path):
    first = SimulatedRequestSpec(**_ROW)
    zero = SimulatedRequestSpec(0, "other", "", 0, 0, 8)
    payload = "\n" + json.dumps({**_ROW, "extra_telemetry": "ignored"}) + "\n\n" + json.dumps(asdict(zero)) + "\n"
    path = tmp_path / "trace.jsonl"
    path.write_text(payload, encoding="utf-8")
    assert capacity.parse_trace_jsonl(payload) == capacity.load_trace_jsonl(payload) == [first, zero]
    assert capacity.load_trace_jsonl(path) == [first, zero]
    with pytest.raises(ValueError, match="line 1"):
        capacity.load_trace_jsonl(str(path))
    assert capacity.parse_trace_jsonl("\n\n") == []


@pytest.mark.parametrize(("bad", "field"), [
    ("{not JSON}", "JSON"),
    ("[]", "object"),
    (json.dumps({key: value for key, value in _ROW.items() if key != "output_tokens"}), "output_tokens"),
    (json.dumps({**_ROW, "arrival_ms": -1}), "arrival_ms"),
    (json.dumps({**_ROW, "arrival_ms": float("nan")}), "JSON"),
    (json.dumps({**_ROW, "arrival_ms": True}), "arrival_ms"),
    (json.dumps({**_ROW, "tenant_id": ""}), "tenant_id"),
    (json.dumps({**_ROW, "prefix_key": 21}), "prefix_key"),
    (json.dumps({**_ROW, "prefix_key": "\ud800"}), "prefix_key"),
    (json.dumps({**_ROW, "prompt_tokens": 2.5}), "prompt_tokens"),
    (json.dumps({**_ROW, "cached_prefix_tokens": 65}), "cached_prefix_tokens"),
    (json.dumps({**_ROW, "output_tokens": 0}), "output_tokens"),
])
def test_malformed_rows_report_physical_line_numbers(bad, field):
    content = json.dumps(_ROW) + "\n\n" + bad
    with pytest.raises(ValueError, match=rf"line 3: .*{field}"):
        capacity.parse_trace_jsonl(content)


def test_invalid_utf8_in_file_reports_its_line(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_bytes((json.dumps(_ROW) + "\n\n").encode() + b'{"tenant_id":"\xff"}\n')
    with pytest.raises(ValueError, match="line 3: .*UTF-8"):
        capacity.load_trace_jsonl(path)


def test_candidate_grid_uses_requested_prices_and_memory_modes():
    configs = capacity.build_default_candidate_topologies(anchor_hourly_usd=19, spot_hourly_usd=7)
    assert isinstance(configs, tuple)
    exactly = [
        ("1x-anchor-int8-plain", 1, 0, 1280, 0),
        ("1x-anchor-int4-dspark", 1, 0, 2400, 7),
        ("1x-anchor-2x-spot-int4-dspark", 1, 2, 2400, 7),
        ("3x-anchor-int4-dspark", 3, 0, 2400, 7),
    ]
    assert [(c.name, c.anchor_replicas, c.spot_replicas, c.hbm_kv_pages_per_replica, c.draft_depth)
            for c in configs] == exactly
    assert all(c.anchor_hourly_usd == 19 and c.spot_hourly_usd == 7 for c in configs)


def test_study_matches_real_ranker_and_markdown_and_prefers_explicit_path(tmp_path):
    path = tmp_path / "trace.jsonl"
    row2 = {**_ROW, "arrival_ms": 1000.0, "tenant_id": "tenant-2"}
    path.write_text(json.dumps(_ROW) + "\n" + json.dumps(row2), encoding="utf-8")
    result = capacity.run_capacity_study(
        preset="not-used", trace_path=path, ttft_slo_ms=200, itl_slo_ms=100,
        min_slo_attainment=1, anchor_hourly_usd=19, spot_hourly_usd=7,
    )
    real = DiscreteEventFleetSimulatorV3(ttft_slo_ms=200, itl_slo_ms=100).rank_configurations(
        capacity.build_default_candidate_topologies(anchor_hourly_usd=19, spot_hourly_usd=7),
        [SimulatedRequestSpec(**_ROW), SimulatedRequestSpec(**row2)], min_slo_attainment=1,
    )
    assert result["trace_request_count"] == 2 and result["meets_slo_target"]
    assert result["recommended_config"] == real[0].config_name
    assert result["ranked_reports"] == [asdict(row) for row in real]
    assert result["markdown"] == format_simulation_comparison_markdown(real)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_unachievable_slo_keeps_best_rank_but_cost_is_strict_json_null(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(_ROW), encoding="utf-8")
    report = capacity.run_capacity_study(trace_path=path, ttft_slo_ms=0, itl_slo_ms=0)
    assert report["trace_request_count"] == 1 and not report["meets_slo_target"]
    assert report["recommended_config"] == report["ranked_reports"][0]["config_name"]
    assert all(row["cost_per_million_goodput_tokens_usd"] is None for row in report["ranked_reports"])
    assert "—" in report["markdown"]
    json.dumps(report, allow_nan=False)


def test_empty_trace_does_not_recommend_an_unmeasured_configuration(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    report = capacity.run_capacity_study(preset=None, trace_path=path, min_slo_attainment=0)
    assert report["trace_request_count"] == 0
    assert report["recommended_config"] is None and not report["meets_slo_target"]
    json.dumps(report, allow_nan=False)


def test_preset_runner_uses_the_requested_seed_and_produces_a_serializable_study():
    kwargs = {"preset": "coding-swarm-16", "seed": 123}
    result = capacity.run_capacity_study(**kwargs)
    assert result == capacity.run_capacity_study(**kwargs)
    assert result["trace_request_count"] == len(capacity.build_preset_trace("coding-swarm-16", seed=123))
    assert len(result["ranked_reports"]) == 4
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="preset or trace"):
        capacity.run_capacity_study(preset=None)


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "fleet_capacity_cli_runner.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(capacity.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
