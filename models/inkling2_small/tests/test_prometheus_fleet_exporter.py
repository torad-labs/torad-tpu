"""Exercise fleet text exposition and alert transitions without a live TPU."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import prometheus_fleet_exporter as exporter


def test_prometheus_merge_groups_families_and_escapes_replica_labels():
    replica = 'tpu-"\\\nwest'
    left = (
        '# HELP latency Latency in seconds\n# TYPE latency histogram\n'
        'latency_bucket{le="+Inf",tenant="x},y\\"z"} 4\n'
        'latency_count{tenant="x},y\\"z"} 4\nlatency_sum{tenant="x},y\\"z"} 0.7\n'
        '# HELP scheduler_up Scheduler health\n# TYPE scheduler_up gauge\nscheduler_up 1 123\n'
    )
    right = (
        '# TYPE latency histogram\n# HELP latency Latency in seconds\n'
        'latency_bucket{le="+Inf",tenant="other"} 2\n'
        'latency_count{tenant="other"} 2\nlatency_sum{tenant="other"} 0.2\n'
        'scheduler_up{} 0\n'
    )
    result = exporter.merge_prometheus_text_blocks({"z": right, replica: left})

    assert result == exporter.merge_prometheus_text_blocks({replica: left, "z": right})
    labels = r'replica="tpu-\"\\\nwest"'
    assert result.splitlines() == [
        "# HELP latency Latency in seconds",
        "# TYPE latency histogram",
        r'latency_bucket{le="+Inf",tenant="x},y\"z",' + labels + "} 4",
        r'latency_count{tenant="x},y\"z",' + labels + "} 4",
        r'latency_sum{tenant="x},y\"z",' + labels + "} 0.7",
        'latency_bucket{le="+Inf",tenant="other",replica="z"} 2',
        'latency_count{tenant="other",replica="z"} 2',
        'latency_sum{tenant="other",replica="z"} 0.2',
        "# HELP scheduler_up Scheduler health",
        "# TYPE scheduler_up gauge",
        "scheduler_up{" + labels + "} 1 123",
        'scheduler_up{replica="z"} 0',
    ]
    assert result.endswith("\n")


def test_merge_preserves_existing_replica_identity_under_an_unoccupied_label():
    merged = exporter.merge_prometheus_text_blocks(
        {"gateway": 'up{shard="worker",exported_shard="previous",tenant="a"} 1\n'},
        replica_label="shard",
    )
    assert merged == 'up{exported_exported_shard="worker",exported_shard="previous",tenant="a",shard="gateway"} 1\n'
    with pytest.raises(ValueError, match="replica_label"):
        exporter.merge_prometheus_text_blocks({}, replica_label="bad,label")


def test_openmetrics_merge_has_one_terminator_and_preserves_exemplars():
    source = (
        '# HELP requests Requests processed\n# TYPE requests counter\n'
        'requests_total 4.0 12.5 # {trace_id="a"} 1.0 12.4\n# EOF\n'
    )
    out = exporter.merge_prometheus_text_blocks({"tpu-b": source, "tpu-a": source})
    assert out == (
        '# HELP requests Requests processed\n# TYPE requests counter\n'
        'requests_total{replica="tpu-a"} 4.0 12.5 # {trace_id="a"} 1.0 12.4\n'
        'requests_total{replica="tpu-b"} 4.0 12.5 # {trace_id="a"} 1.0 12.4\n# EOF\n'
    )


def test_mixed_exposition_uses_prometheus_counter_names_and_millisecond_timestamps():
    prometheus = '# TYPE requests_total counter\nrequests_total 3 12000\n'
    openmetrics = (
        '# HELP requests Requests processed\n# TYPE requests counter\n'
        'requests_total 4.0 12.5 # {trace_id="a"} 1.0 12.4\n# EOF\n'
    )
    assert exporter.merge_prometheus_text_blocks({"a": prometheus, "b": openmetrics}) == (
        '# HELP requests_total Requests processed\n# TYPE requests_total counter\n'
        'requests_total{replica="a"} 3 12000\nrequests_total{replica="b"} 4.0 12500\n'
    )


def test_incompatible_sample_types_fail_instead_of_misclassifying_data():
    with pytest.raises(ValueError, match="conflicting TYPE.*load"):
        exporter.merge_prometheus_text_blocks(
            {"a": "# TYPE load counter\nload 1\n", "b": "# TYPE load gauge\nload 0\n"}
        )
    assert exporter.merge_prometheus_text_blocks({}) == "\n"


def test_component_metric_names_follow_actual_snapshot_shapes():
    text = exporter.render_engine_component_gauges(
        dspark_stats={"global_drift_alert": True, "decisions_total": 9, "dspark_steps_chosen": 4},
        moe_stats={"observed_batches": 3, "total_active_tiles": 15},
        governor_stats={"ticks_total": 7, "conflict_overrides_total": 2, "regime_counts": {"idle": 6}},
        hedger_stats={"replicas": {"a": {"ejections": 2}, "b": {"ejections": 1}}},
    )
    expected = {
        "dspark_drift_alert": ("gauge", 1),
        "dspark_decisions_total": ("counter", 9),
        "dspark_steps_chosen_total": ("counter", 4),
        "moe_observed_batches_total": ("counter", 3),
        "moe_active_tiles_total": ("counter", 15),
        "governor_ticks_total": ("counter", 7),
        "governor_conflict_overrides_total": ("counter", 2),
        "hedger_circuit_breaker_trips_total": ("counter", 3),
    }
    for suffix, (kind, value) in expected.items():
        name = f"torad_tpu_{suffix}"
        assert text.count(f"# HELP {name} ") == 1
        assert text.count(f"# TYPE {name} {kind}\n") == 1
        assert f"{name} {value}\n" in text
    assert len(text.splitlines()) == 3 * len(expected)
    assert exporter.render_engine_component_gauges() == ""


def test_alert_transitions_once_and_remains_active_until_consecutive_healthy_checks():
    evaluator = exporter.StatefulFleetAlertEvaluatorV3(
        thresholds={"itl_p95_ms": 10},
        rules={"itl_p95_ms": exporter.AlertRuleSpecV3("DecodeSlow", "critical", 2, 3, "Decode is slow")},
    )

    def eval_at(value):
        return evaluator.evaluate_replica("west", {"itl_p95_ms": value})

    assert not eval_at(10)
    pending, = eval_at(11)
    assert (pending.name, pending.severity, pending.state, pending.replica_id) == (
        "DecodeSlow", "critical", "pending", "west"
    )
    assert pending.threshold == 10 and pending.observed_value == 11
    assert "Decode is slow" in pending.summary and not evaluator.active_alerts()

    firing, = eval_at(12)
    assert firing.state == "firing"
    assert not eval_at(13)
    assert evaluator.active_alerts()[0].observed_value == 13

    assert not eval_at(8)
    assert not eval_at(9)
    assert not eval_at(12)  # Break recovery without emitting a duplicate firing.
    assert not eval_at(8)
    assert not eval_at(9)
    resolved, = eval_at(10)
    assert resolved.state == "resolved"
    assert not evaluator.active_alerts()
    assert not eval_at(9)
    assert eval_at(11)[0].state == "pending"


def test_missing_and_nonfinite_telemetry_break_streaks_without_resolving_alerts():
    evaluator = exporter.StatefulFleetAlertEvaluatorV3(thresholds={"hbm_utilization": 0.8})

    def eval_at(value):
        return evaluator.evaluate_replica("a", {"hbm_utilization": value})

    assert eval_at(0.9)[0].state == "pending"
    assert evaluator.evaluate_replica("a", {}) == ()
    assert eval_at(0.9)[0].state == "pending"
    assert eval_at(0.99)[0].state == "firing"
    assert eval_at(0.7) == ()
    assert eval_at(float("nan")) == ()
    assert eval_at(0.6) == ()
    assert evaluator.active_alerts()[0].state == "firing"
    assert eval_at(0.6)[0].state == "resolved"


def test_default_rules_cover_every_signal_and_replicas_do_not_share_streaks():
    evaluator = exporter.StatefulFleetAlertEvaluatorV3()
    failing = {
        "itl_p95_ms": 1_000, "ttft_p95_ms": 5_000, "hbm_utilization": 0.99,
        "dspark_drift_alert": True, "canary_healthy": False, "open_circuits": 1,
    }
    for replica_id in ("tpu-b", "tpu-a"):
        pending = evaluator.evaluate_replica(replica_id, failing)
        assert len({alert.name for alert in pending}) == 6
        assert {alert.state for alert in pending} == {"pending"}
    assert not evaluator.active_alerts()

    firing = evaluator.evaluate_replica("tpu-a", failing)
    assert len(firing) == 6 and {alert.state for alert in firing} == {"firing"}
    assert evaluator.active_alerts() == firing
    assert "critical" in {alert.severity for alert in firing}


def test_parallel_replicas_publish_no_duplicate_transition():
    evaluator = exporter.StatefulFleetAlertEvaluatorV3(
        rules={"open_circuits": exporter.AlertRuleSpecV3("CircuitOpen", "critical", 1, 1)}
    )
    replicas = [f"tpu-{i}" for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda replica: evaluator.evaluate_replica(replica, {"open_circuits": 1}),
                     replicas * 8)
        )
    transitions = [alert for group in results for alert in group]
    assert len(transitions) == len(replicas)
    assert {alert.replica_id for alert in transitions} == set(replicas)
    assert {alert.state for alert in transitions} == {"firing"}


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(exporter.__file__).name
    shutil.copyfile(exporter.__file__, source)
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
