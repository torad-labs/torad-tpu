"""Behavior and concurrency tests for the serving flight recorder."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import flight_recorder
from models.inkling2_small.serving.flight_recorder import (
    ServingFlightRecorderV3,
    sanitize_Correlation_id,
    verify_and_load_incident_bundle,
)
from models.inkling2_small.serving.slo_telemetry import RollingSLORecorderV3


def _codes(recorder, **kwargs):
    return [finding.code for finding in recorder.detect_anomalies(**kwargs)]


def _new_recorder(**kwargs):
    return ServingFlightRecorderV3(clock=lambda: 1000.0, **kwargs)


def test_ring_keeps_only_newest_events_and_counts():
    recorder = _new_recorder(max_events=3)
    kinds = ["live_preempt", "request_admit", "decode_step", "request_done", "decode_step"]
    assert [recorder.record(kind) for kind in kinds] == [1, 2, 3, 4, 5]
    assert [event["seq"] for event in recorder.recent_events()] == [3, 4, 5]
    assert recorder.stats() == {
        "total_recorded": 5,
        "buffered_events": 3,
        "max_events": 3,
        "counts_by_kind": {"decode_step": 2, "request_done": 1},
        "redacted_field_attempts": 0,
    }


def test_recent_filters_before_taking_the_tail():
    recorder = _new_recorder()
    for i in range(8):
        recorder.record("decode_step" if i % 2 else "prefill_chunk")
    assert [ev["seq"] for ev in recorder.recent_events(kind="decode_step", since_seq=2)] == [4, 6, 8]
    assert [ev["seq"] for ev in recorder.recent_events(limit=2, kind="decode_step")] == [6, 8]
    assert recorder.recent_events(limit=0) == []
    assert recorder.recent_events(since_seq=8) == []


def test_recent_results_cannot_modify_the_ring():
    recorder = _new_recorder()
    recorder.record("decode_step", itl_ms=1)
    event = recorder.recent_events()[0]
    event["metrics"]["prompt"] = "raw contents"
    event["metrics"]["itl_ms"] = 600
    assert recorder.recent_events()[0]["metrics"] == {"itl_ms": 1}


def test_unknown_kind_is_rejected_without_consuming_a_sequence():
    recorder = _new_recorder()
    with pytest.raises(ValueError):
        recorder.record("private raw event name")
    assert recorder.record("spot_signal", signal="preempted") == 1


def test_nonpositive_capacity_is_rejected():
    with pytest.raises(ValueError):
        _new_recorder(max_events=0)


def test_record_drops_raw_strings_and_keys_and_pseudonymizes_identifiers():
    recorder = _new_recorder()
    corr_id = "session-marcos-private"
    recorder.record(
        "request_admit",
        corr_id,
        prompt="secret user code",
        api_key="sk-123",
        messages=[{"content": "private message"}],
        tenant_id="private-tenant",
        request_id="private-request",
        session_id=corr_id,
        pending_requests=4,
        reason="private reason",
        **{"private key name": 99, "AUTHORIZATION": "private authorization"},
    )
    events = recorder.recent_events()
    event = events[0]
    tag = hashlib.sha256(corr_id.encode()).hexdigest()[:16]
    assert event["corr_id"] == sanitize_Correlation_id(corr_id) == tag
    assert event["metrics"] == {
        "tenant_id": sanitize_Correlation_id("private-tenant"),
        "request_id": sanitize_Correlation_id("private-request"),
        "session_id": tag,
        "pending_requests": 4,
    }
    assert recorder.stats()["redacted_field_attempts"] == 4
    raw = recorder.export_incident_bundle().decode()
    for private in (corr_id, "secret user code", "sk-123", "private"):
        assert private not in str(events) and private not in raw


def test_disabling_identifier_hashing_omits_identifiers_instead_of_leaking_them():
    recorder = _new_recorder(hash_identifiers=False)
    recorder.record("request_admit", "private-session", tenant_id="private-tenant")
    assert recorder.recent_events()[0]["corr_id"] == ""
    assert recorder.recent_events()[0]["metrics"] == {}
    assert b"private" not in recorder.export_incident_bundle()
    assert sanitize_Correlation_id("") == ""


def test_plain_scalars_and_fixed_enums_only():
    class TaggedInt(int):
        pass

    recorder = _new_recorder()
    recorder.record("decode_step", itl_ms=float("nan"), accepted_tokens=TaggedInt(1), drafted_tokens=1 << 1000)
    recorder.record("spot_signal", signal="preempted", duration_ms=2.5)
    assert recorder.recent_events()[0]["metrics"] == {}
    assert recorder.recent_events()[1]["metrics"] == {"signal": "preempted", "duration_ms": 2.5}


def test_nested_extra_metrics_scrub_private_keys_and_values_before_export():
    recorder = _new_recorder()
    extras = {
        "prefix_cache": {"parked_hits": 10, "prompt": "secret user code",
                         "nested": [{"api_key": "sk-123", "messages": ["raw messages"]}]},
        "slo": {"max_itl_ms": {"max": 640.0, "reasoning": "private reasoning"}},
        "private tenant key": {"authorization": "private auth", "tokens": 7},
        "request_id": "private request",
        "description": "raw text under another field",
    }
    raw = recorder.export_incident_bundle(extra_metrics=extras)
    loaded = verify_and_load_incident_bundle(raw)
    assert loaded["extra_metrics"] == {
        "prefix_cache": {"parked_hits": 10, "nested": [{}]},
        "slo": {"max_itl_ms": {"max": 640.0}},
        "request_id": sanitize_Correlation_id("private request"),
    }
    assert loaded["stats"]["redacted_field_attempts"] == recorder.stats()["redacted_field_attempts"] == 5
    for forbidden in ("prompt", "api_key", "messages", "reasoning", "authorization"):
        assert forbidden.encode() not in raw
    for private in ("secret user code", "sk-123", "raw messages", "private", "raw text"):
        assert private.encode() not in raw
    assert extras["prefix_cache"]["prompt"] == "secret user code"


@pytest.mark.parametrize(
    "evicts,matches,expected", [(19, 0, False), (20, 9, False), (21, 9, True)],
)
def test_windowed_cache_storm_thresholds(evicts, matches, expected):
    recorder = _new_recorder()
    for _ in range(evicts):
        recorder.record("cache_evict")
    for _ in range(matches):
        recorder.record("cache_match")
    assert ("CACHE_THRASH_STORM" in _codes(recorder)) is expected


def test_exact_production_parked_eviction_signature():
    recorder = _new_recorder()
    finding, = recorder.detect_anomalies(prefix_cache_stats={"parked_evictions": 1705, "parked_hits": 10})
    assert finding.code == "CACHE_THRASH_STORM"
    assert finding.severity == "critical"
    assert finding.evidence["parked_eviction_ratio"] == pytest.approx(1705 / 1715)


@pytest.mark.parametrize("evictions,hits", [(19, 0), (20, 5), (0, 0)])
def test_parked_cache_thresholds_do_not_trigger_early(evictions, hits):
    assert _codes(_new_recorder(), prefix_cache_stats={"parked_evictions": evictions, "parked_hits": hits}) == []


@pytest.mark.parametrize(
    "latency,work,expected",
    [(500.0, {"tokens": 1024}, False), (501.0, {"tokens": 1023}, False),
     (501.0, {"tokens": 1024, "cold": False}, False), (501.0, {"tokens": 1024}, True),
     (501.0, {"pending_requests": 4}, True)],
)
def test_prefill_starvation_requires_latency_and_concurrent_pressure(latency, work, expected):
    recorder = _new_recorder()
    recorder.record("decode_step", itl_ms=latency)
    recorder.record("prefill_chunk", **work)
    assert ("PREFILL_DECODE_STARVATION" in _codes(recorder)) is expected


def test_starvation_can_use_real_slo_snapshot_or_request_done():
    recorder = _new_recorder()
    slo = RollingSLORecorderV3(clock=lambda: 1000.0)
    slo.record_request(ttft_ms=100.0, tpot_ms=30.0, max_itl_ms=640.0)
    recorder.record("request_admit", pending_requests=4)
    assert _codes(recorder) == []
    assert _codes(recorder, slo_snapshot=slo.snapshot()) == ["PREFILL_DECODE_STARVATION"]
    recorder.record("request_done", max_itl_ms=600.0)
    assert _codes(recorder) == ["PREFILL_DECODE_STARVATION"]


def test_old_events_cannot_combine_with_fresh_pressure():
    now = [1000.0]
    recorder = ServingFlightRecorderV3(clock=lambda: now[0])
    recorder.record("decode_step", max_itl_ms=600)
    for _ in range(20):
        recorder.record("cache_evict")
    now[0] += 1
    recorder.record("prefill_chunk", tokens=1024)
    assert _codes(recorder, window_s=1) == ["CACHE_THRASH_STORM", "PREFILL_DECODE_STARVATION"]
    assert _codes(recorder, window_s=0.5) == []


@pytest.mark.parametrize("steps,accepted_two,expected", [(29, 0, False), (40, 14, False), (40, 13, True)])
def test_speculative_collapse_uses_only_drafted_steps(steps, accepted_two, expected):
    recorder = _new_recorder()
    for i in range(steps):
        recorder.record("decode_step", speculative_enabled=True, accepted_tokens=1 + (i < accepted_two))
    for _ in range(50):
        recorder.record("decode_step", speculative_enabled=False, accepted_tokens=3)
        recorder.record("decode_step", speculative_enabled=True)
    assert ("SPECULATIVE_ACCEPTANCE_COLLAPSE" in _codes(recorder)) is expected


@pytest.mark.parametrize("free,total,expected", [(4, 100, True), (5, 100, False), (0, 0, False)])
def test_hbm_free_page_threshold(free, total, expected):
    assert ("HBM_PAGE_EXHAUSTION_RISK" in _codes(
        _new_recorder(), hbm_free_pages=free, hbm_total_pages=total,
    )) is expected


def test_three_preemptions_warn_without_a_page_snapshot():
    recorder = _new_recorder()
    for _ in range(2):
        recorder.record("live_preempt")
    assert _codes(recorder) == []
    recorder.record("live_preempt")
    assert _codes(recorder) == ["HBM_PAGE_EXHAUSTION_RISK"]


def test_compaction_surge_counts_overrun_trims_not_guard_checks():
    recorder = _new_recorder()
    for _ in range(7):
        recorder.record("compaction_guard", overrun_trim=False)
    for _ in range(2):
        recorder.record("compaction_guard", overrun_trim=True)
    assert _codes(recorder) == []
    recorder.record("compaction_guard", trimmed_messages=3)
    assert _codes(recorder) == ["COMPACTION_TRIM_SURGE"]


def test_healthy_mixed_operation_has_no_findings():
    recorder = _new_recorder()
    assert _codes(recorder) == []
    for _ in range(40):
        recorder.record("decode_step", itl_ms=100, speculative_enabled=True, accepted_tokens=2)
        recorder.record("cache_match", matched_tokens=1024)
    recorder.record("prefill_chunk", tokens=4096, pending_requests=4)
    assert _codes(recorder, hbm_free_pages=25, hbm_total_pages=100) == []


def test_bundle_roundtrip_tail_determinism_and_internal_consistency():
    recorder = _new_recorder()
    for _ in range(3):
        recorder.record("live_preempt")
    raw = recorder.export_incident_bundle(tail_events=2)
    assert raw == recorder.export_incident_bundle(tail_events=2)
    bundle = verify_and_load_incident_bundle(raw)
    assert bundle["version"] == 1
    assert bundle["created_at_monotonic"] == 1000.0
    assert bundle["stats"] == recorder.stats()
    assert [ev["seq"] for ev in bundle["events"]] == [2, 3]
    assert bundle["anomalies"][0]["code"] == "HBM_PAGE_EXHAUSTION_RISK"
    assert len(bundle["crc32_hex"]) == 8
    assert verify_and_load_incident_bundle(recorder.export_incident_bundle(tail_events=0))["events"] == []


def test_bundle_checksum_rejects_a_changed_metric():
    recorder = _new_recorder()
    recorder.record("decode_step", itl_ms=10)
    bundle = json.loads(recorder.export_incident_bundle())
    bundle["events"][0]["metrics"]["itl_ms"] = 99
    with pytest.raises(ValueError, match="CRC32"):
        verify_and_load_incident_bundle(json.dumps(bundle).encode())


@pytest.mark.parametrize("raw", [b"\xff", b"{", b"[]", b'{"version":1}', b'{"version":1,"version":1}'])
def test_bundle_loader_rejects_corruption(raw):
    with pytest.raises(ValueError):
        verify_and_load_incident_bundle(raw)


def test_sixteen_writers_can_detect_and_snapshot_during_wraparound():
    recorder = _new_recorder(max_events=256)
    start = threading.Barrier(16)

    def worker():
        start.wait()
        written = []
        for i in range(128):
            written.append(recorder.record("decode_step", itl_ms=100, accepted_tokens=2, speculative_enabled=True))
            if i % 16 == 0:
                assert _codes(recorder) == []
                tail = recorder.recent_events(limit=8)
                assert [ev["seq"] for ev in tail] == sorted({ev["seq"] for ev in tail})
        return written

    with ThreadPoolExecutor(max_workers=16) as workers:
        batches = list(workers.map(lambda _: worker(), range(16)))
    assert sorted(seq for batch in batches for seq in batch) == list(range(1, 2049))
    assert [ev["seq"] for ev in recorder.recent_events(limit=256)] == list(range(1793, 2049))
    assert recorder.stats()["counts_by_kind"] == {"decode_step": 256}


def test_cython_native_extension_compiles_and_records(tmp_path):
    pytest.importorskip("Cython")
    pytest.importorskip("setuptools")
    source = Path(flight_recorder.__file__)
    shutil.copyfile(source, tmp_path / "flight_recorder.py")
    compile_result = subprocess.run(
        [sys.executable, "-m", "Cython.Build.Cythonize", "-i", "flight_recorder.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert compile_result.returncode == 0, compile_result.stdout + compile_result.stderr
    smoke = subprocess.run(
        [sys.executable, "-c",
         "import importlib.machinery as m, flight_recorder as f; "
         "assert any(f.__file__.endswith(s) for s in m.EXTENSION_SUFFIXES); "
         "r = f.ServingFlightRecorderV3(); r.record('decode_step', itl_ms=42); "
         "assert f.verify_and_load_incident_bundle(r.export_incident_bundle())"
         "['events'][0]['metrics'] == {'itl_ms': 42}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
