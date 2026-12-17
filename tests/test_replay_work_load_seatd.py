"""Unit tests for benchmarks/replay_work_load_seatd.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from benchmarks import legacy_soak as legacy
from benchmarks import replay_work_load_seatd as rw


def test_parse_work_snapshot_from_zip_and_fallback(tmp_path: Path) -> None:
    fallback = legacy.parse_work_snapshot(tmp_path / "does-not-exist.zip")
    assert fallback.binary_sha == "806d5c9"
    assert fallback.cold_9k_ttft_ms == pytest.approx(199_056.0)

    zpath = tmp_path / "snap.zip"
    m1 = {
        "total_decode_tokens": 1000,
        "total_prefill_tokens": 2000,
        "slo": {"now": 100.0},
    }
    m2 = {
        "total_decode_tokens": 1700,
        "total_prefill_tokens": 4800,
        "dspark_avg_accepted_per_step": 3.42,
        "slo": {
            "now": 110.0,
            "ttft_ms": {"count": 10, "p50": 2100.0, "p95": 180000.0, "max": 250000.0},
            "tpot_ms": {"count": 10, "p50": 24.5},
            "max_itl_ms": {"count": 10, "p95": 15000.0, "max": 20500.0},
        },
        "prefix_cache": {"hit_rate": 0.96, "tiered_kv": {"host_only": 412}},
        "prefill_storm_guard": {"heavy_admission_deferrals": 12345},
    }
    csv_rows = "\n".join(
        [
            "prompt_tokens,cached_tokens,ttft_ms",
            "253000,252000,1400",
            "252000,251000,1600",
            "220000,218000,185000",
            "8650,0,192000",
        ]
    )
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("snap/metrics-1.json", json.dumps(m1))
        zf.writestr("snap/metrics-2.json", json.dumps(m2))
        zf.writestr("snap/gateway-last20.csv", csv_rows)

    parsed = legacy.parse_work_snapshot(zpath)
    assert parsed.decode_tok_s == pytest.approx(70.0)
    assert parsed.prefill_tok_s == pytest.approx(280.0)
    assert parsed.dspark_avg_accepted == pytest.approx(3.42)
    assert parsed.cold_9k_ttft_ms == pytest.approx(192_000.0)
    assert parsed.parked_220k_ttft_ms == pytest.approx(185_000.0)
    assert parsed.heavy_admission_deferrals == 12345
    assert parsed.host_only_pages == 412


def test_live_command_refuses_missing_or_reused_history():
    sid = "11111111-2222-4333-8444-555555555555"
    assert rw.main(["--model", "inkling"]) == 2
    assert rw.main(["--model", "inkling", "--concurrency", "2",
                    "--approved-session", sid, "--approved-session", sid]) == 2


@pytest.mark.parametrize("count", [1, 31, 32])
def test_real_client_plan_starts_every_session_at_long_context(count):
    lanes = rw.build_lane_specs(concurrency=count)
    assert len(lanes) == len({lane.seat_name for lane in lanes}) == count
    for lane in lanes:
        assert lane.target_total_tokens >= 200_000
        assert lane.seeded_history_tokens == 0
        assert lane.warmup_needed is True
        assert lane.turns >= 2
        assert "Read" in rw.coding_prompt(lane, 0)


@pytest.mark.parametrize("mode", ["quick", "full", "chaos", "soak16"])
def test_mixed_context_profiles_cannot_launch(mode):
    with pytest.raises(SystemExit) as rejected:
        rw.parse_args(["--model", "inkling", "--mode", mode])
    assert rejected.value.code == 2


def test_build_seatd_commands_seeded_vs_cold(tmp_path: Path) -> None:
    seeded_spec = rw.LaneSpec("hot-250k", "replay-hot", "hot_burst", 252_000, 234_000, 0.0, 4, 1.0, warmup_needed=True)
    cold_spec = rw.LaneSpec("cold-9k", "replay-cold", "cold_victim", 26_000, 0, 5.0, 1, 0.0, inline_prompt_tokens=8_650)
    sid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    d_seed, l_seed = legacy.build_seatd_commands(
        seeded_spec,
        work_dir=tmp_path,
        model_selector=legacy.DEFAULT_SPLICE_MODEL,
        session_id=sid,
        work_label="tpu-work-replay",
        resume_seeded=True,
        add_dir=tmp_path / "sandbox",
    )
    assert d_seed[:3] == ["seatd", "declare", "replay-hot"]
    assert "--if-absent" in d_seed
    assert "--harness-session" in d_seed and sid in d_seed
    assert "--strict-mcp-config" in d_seed
    assert "--add-dir" in d_seed and str(tmp_path / "sandbox") in d_seed
    assert f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={rw.TARGET_CONTEXT_WINDOW_TOKENS}" in d_seed
    assert "--session-id" not in d_seed
    assert l_seed == ["seatd", "resume", "replay-hot", "--session", sid, "--json"]

    d_cold, l_cold = legacy.build_seatd_commands(
        cold_spec,
        work_dir=tmp_path,
        model_selector=legacy.DEFAULT_SPLICE_MODEL,
        session_id=sid,
        work_label="tpu-work-replay",
        seat_group="tpu-slice",
        resume_seeded=False,
        if_absent=False,
    )
    assert "--if-absent" not in d_cold
    assert "--harness-session" not in d_cold
    assert "--group" in d_cold and "tpu-slice" in d_cold
    assert "--resume" not in d_cold
    assert "--session-id" not in d_cold
    assert l_cold[:3] == ["seatd", "start", "replay-cold"]
    assert f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={rw.TARGET_CONTEXT_WINDOW_TOKENS}" in l_cold


def test_benchmark_never_approves_a_trust_dialog(monkeypatch):
    def run(cmd, **_kwargs):
        assert cmd[1] in ("status", "submit-draft")
        assert "--draft" not in cmd
        if cmd[1] == "status":
            return subprocess.CompletedProcess(cmd, 0, '{"result":{"activity":{"state":"waiting"}}}', "")
        return subprocess.CompletedProcess(cmd, 5, '{"ok":false,"error":"DIALOG_OPEN"}', "")

    monkeypatch.setattr(rw, "_run_cmd", run)
    ok, _ = rw._wait_seat_ready("seat-a")
    assert not ok


def test_split_jsonl_dedup_nonterminal_and_marker_isolation(tmp_path: Path) -> None:
    tpath = tmp_path / "split.jsonl"
    ts = "2026-12-01T20:00:01.000Z"
    records = [
        # Seeded turn must be ignored.
        {"type": "assistant", "timestamp": ts, "message": {"id": "msg_replay_1_done", "stop_reason": "end_turn", "content": [{"type": "text", "text": "seeded"}]}},
        # Turn A prompt + split multi-row assistant message (same message.id, usage on both rows!)
        {"type": "user", "timestamp": ts, "message": {"role": "user", "content": "Turn A\n[replay-turn:s:storm:0:aaaa1111]"}},
        {"type": "assistant", "timestamp": ts, "message": {"id": "msg_live_a1", "stop_reason": None, "content": [{"type": "thinking", "thinking": "..."}], "usage": {"input_tokens": 25_000, "output_tokens": 10}}},
        {"type": "assistant", "timestamp": ts, "message": {"id": "msg_live_a1", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {}}], "usage": {"input_tokens": 25_000, "output_tokens": 25}}},
        {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "file body", "is_error": False}]}},
        # Non-terminal text row (stop_reason=None) MUST NOT count as completed.
        {"type": "assistant", "timestamp": ts, "message": {"id": "msg_live_a2", "stop_reason": None, "content": [{"type": "text", "text": "partial"}], "usage": {"input_tokens": 26_000, "output_tokens": 15}}},
    ]
    tpath.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    assert rw._count_completed_assistant_turns(tpath) == 0
    assert rw._has_completed_reply_for_marker(tpath, "[replay-turn:s:storm:0:aaaa1111]") == (True, False)

    # Terminal row completes Turn A, NOT Turn B.
    records.append(
        {"type": "assistant", "timestamp": ts, "message": {"id": "msg_live_a2", "stop_reason": "end_turn", "content": [{"type": "text", "text": "done A"}], "usage": {"input_tokens": 26_000, "output_tokens": 80}}}
    )
    tpath.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    assert rw._count_completed_assistant_turns(tpath) == 1
    assert rw._has_completed_reply_for_marker(tpath, "[replay-turn:s:storm:0:aaaa1111]") == (True, True)
    assert rw._has_completed_reply_for_marker(tpath, "[replay-turn:s:storm:1:bbbb2222]") == (False, False)

    # Deduplicated stats: 2 unique API calls (msg_live_a1 + msg_live_a2), 1 unique Read tool call.
    stats = rw.parse_transcript_stats(tpath, after_iso="2026-12-01T20:00:00.000Z")
    assert len(stats["usages"]) == 2
    assert stats["tool_calls"] == 1
    assert stats["read_tool_calls"] == 1
    assert stats["failed_tool_results"] == 0
    assert stats["max_prompt_tokens"] == 26_000


def test_disconnect_requires_verified_midstream_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tpath = tmp_path / "disc.jsonl"
    marker = "[replay-turn:seat-d:storm:0:12345678]"

    def _cp(rc: int, state: str = "") -> subprocess.CompletedProcess[str]:
        out = json.dumps({"ok": rc == 0, "result": {"activity": {"state": state}}}) if state else ""
        return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr="")

    # Case 1: seat dies instead of entering working -> FAIL
    seq_dead = [_cp(0), _cp(0, "dead")]
    monkeypatch.setattr(rw, "_run_cmd", lambda *_a, **_k: seq_dead.pop(0))
    tm_dead = rw._send_turn_and_wait("seat-d", "prompt", transcript_path=tpath, phase="storm", turn_idx=0, interrupt_after_s=0.01, marker_override=marker)
    assert tm_dead.ok is False
    assert "did not enter working" in tm_dead.error

    # Write real transcript evidence showing delivered prompt + active non-terminal assistant stream.
    ts = "2026-12-01T20:00:01.000Z"
    tpath.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "timestamp": ts, "message": {"role": "user", "content": f"prompt\n{marker}"}}),
                json.dumps({"type": "assistant", "timestamp": ts, "message": {"id": "msg_stream_1", "stop_reason": None, "content": [{"type": "text", "text": "streaming..."}]}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Case 2: seat already finished before interrupt -> FAIL
    seq_early = [_cp(0), _cp(0, "working"), _cp(0, "idle")]
    monkeypatch.setattr(rw, "_run_cmd", lambda *_a, **_k: seq_early.pop(0))
    tm_early = rw._send_turn_and_wait("seat-d", "prompt", transcript_path=tpath, phase="storm", turn_idx=0, interrupt_after_s=0.01, marker_override=marker)
    assert tm_early.ok is False
    assert "not actively streaming" in tm_early.error

    # Case 3: interrupt command itself fails -> FAIL
    seq_intr_fail = [_cp(0), _cp(0, "working"), _cp(0, "working"), _cp(4)]
    monkeypatch.setattr(rw, "_run_cmd", lambda *_a, **_k: seq_intr_fail.pop(0))
    tm_fail = rw._send_turn_and_wait("seat-d", "prompt", transcript_path=tpath, phase="storm", turn_idx=0, interrupt_after_s=0.01, marker_override=marker)
    assert tm_fail.ok is False
    assert "seatd interrupt failed" in tm_fail.error

    # Case 4: verified delivered marker + live assistant stream -> interrupt rc=0 -> idle with no end_turn -> PASS
    seq_ok = [_cp(0), _cp(0, "working"), _cp(0, "working"), _cp(0), _cp(0, "idle")]
    monkeypatch.setattr(rw, "_run_cmd", lambda *_a, **_k: seq_ok.pop(0))
    tm_ok = rw._send_turn_and_wait("seat-d", "prompt", transcript_path=tpath, phase="storm", turn_idx=0, interrupt_after_s=0.01, marker_override=marker)
    assert tm_ok.ok is True
    assert "verified mid-stream interrupt" in tm_ok.reply_preview

    # Case 5: missing transcript / undelivered marker MUST FAIL even when seatd reports working
    missing_path = tmp_path / "missing.jsonl"
    seq_nodeliv = [_cp(0), _cp(0, "working")]
    monkeypatch.setattr(rw, "_run_cmd", lambda *_a, **_k: seq_nodeliv.pop(0))
    monkeypatch.setattr(rw, "_sleep_cancelable", lambda _s, _ev: False)
    # Fast-forward stream deadline by patching monotonic
    t_vals = iter([0.0, 0.0, 100.0, 100.0])
    monkeypatch.setattr(rw.time, "monotonic", lambda: next(t_vals, 200.0))
    tm_nodeliv = rw._send_turn_and_wait("seat-d", "prompt", transcript_path=missing_path, phase="storm", turn_idx=0, interrupt_after_s=0.01, marker_override=marker)
    assert tm_nodeliv.ok is False
    assert "never observed delivered prompt" in tm_nodeliv.error


def test_gateway_health_envelope_parsing() -> None:
    gw_health = {
        "status": "ok",
        "ready": True,
        "gatekeeper_state": "ready",
        "upstream": {"chip0_hbm_gib": 63.4},
    }
    tpu_metrics = {
        "total_decode_tokens": 500,
        "total_prefill_tokens": 2000,
        "hang_watchdog": {"healthy": True},
        "numerical_canary": {"healthy": True},
    }
    ok, hbm = rw._extract_health_fields(200, gw_health, tpu_metrics, metrics_ok=True)
    assert ok is True
    assert hbm == pytest.approx(63.4)

    # Unhealthy TPU canary inside /metrics MUST mark sample unhealthy even if gateway /health omits canary_healthy.
    bad_metrics = {**tpu_metrics, "numerical_canary": {"healthy": False}}
    ok_bad, _ = rw._extract_health_fields(200, gw_health, bad_metrics, metrics_ok=True)
    assert ok_bad is False

    # Missing flags with failed /metrics MUST NOT silently pass.
    ok_miss, _ = rw._extract_health_fields(200, gw_health, {}, metrics_ok=False)
    assert ok_miss is False


def _healthy_scorecard_inputs():
    baseline = rw.WorkBaseline(source="test")
    start_m = {
        "total_prefill_tokens": 10_000,
        "total_decode_tokens": 1_000,
        "dspark_steps": 50,
        "prefix_cache": {"hits": 10, "matched_tokens": 100_000, "hit_rate": 0.90},
        "prefill_storm_guard": {"heavy_admission_deferrals": 5},
    }
    end_m = {
        "total_prefill_tokens": 90_000,
        "total_decode_tokens": 6_000,
        "dspark_steps": 1_550,
        "dspark_avg_accepted_per_step": 3.5,
        "prefix_cache": {"hits": 25, "matched_tokens": 2_500_000, "hit_rate": 0.96, "tiered_kv": {"host_only": 12}},
        "prefill_storm_guard": {"heavy_admission_deferrals": 18, "credit_ms": 420.0},
        "hang_watchdog": {"healthy": True},
        "numerical_canary": {"healthy": True, "live_nan_events": 0},
        "slo": {
            "ttft_ms": {"count": 15, "p50": 1_200.0, "p95": 4_500.0},
            "cold_ttft_ms": {"count": 2, "max": 5_200.0},
            "tpot_ms": {"count": 15, "p50": 18.0},
            "max_itl_ms": {"count": 15, "p95": 180.0, "max": 420.0},
        },
    }
    samples = [
        rw.MetricsSample(ts=100.0, elapsed_s=1.0, scrape_ms=12.0, health_ok=True, health_status=200, metrics={**start_m, "inflight_requests": 2}, chip0_hbm_gib=52.0, metrics_ok=True),
        rw.MetricsSample(ts=200.0, elapsed_s=20.0, scrape_ms=18.5, health_ok=True, health_status=200, metrics={**end_m, "inflight_requests": 7, "active_decode_sessions": 4, "prefilling_sessions": 2, "prefill_storm_guard": {"credit_ms": 150.0}}, chip0_hbm_gib=61.4, metrics_ok=True),
    ]
    lanes = [
        rw.LaneResult("hot-250k", "s-hot", "hot_burst", "id1", "/tmp/1.jsonl", 234_000, target_total_tokens=252_000, storm_turns=[rw.TurnMetric(0, "storm", 190.0, 193.0, 2_800.0, True, 120)], tool_calls_observed=2, read_tool_calls=2, max_prompt_tokens=248_000),
        rw.LaneResult("parked-220k", "s-parked", "parked_victim", "id2", "/tmp/2.jsonl", 201_000, target_total_tokens=220_000, inline_prompt_tokens=1_850, storm_turns=[rw.TurnMetric(0, "storm", 195.0, 210.0, 14_500.0, True, 900)], tool_calls_observed=2, read_tool_calls=2, max_prompt_tokens=218_000),
        rw.LaneResult("cold-9k", "s-cold", "cold_victim", "id3", "/tmp/3.jsonl", 0, target_total_tokens=26_000, inline_prompt_tokens=8_650, storm_turns=[rw.TurnMetric(0, "storm", 196.0, 204.0, 7_800.0, True, 450)], tool_calls_observed=1, read_tool_calls=1, max_prompt_tokens=25_500),
    ]
    return baseline, start_m, end_m, samples, lanes


def test_evaluate_scorecard_pass_and_all_failure_modes() -> None:
    baseline, start_m, end_m, samples, lanes = _healthy_scorecard_inputs()
    sc = rw.evaluate_scorecard(baseline, start_m, end_m, samples, lanes, 40.0, storm_start_ts=150.0)
    assert sc["overall_pass"] is True
    assert sc["agg_decode_tok_s"] == pytest.approx(125.0)
    assert sc["agg_prefill_tok_s"] == pytest.approx(2_000.0)
    assert sc["cold_victim_wall_ms"] == pytest.approx(7_800.0)
    assert sc["parked_victim_wall_ms"] == pytest.approx(14_500.0)
    assert sc["peak_hbm_gib"] == pytest.approx(61.4)
    md = rw.format_markdown_report(sc, lanes)
    assert "# Long-context Claude Code (PASS)" in md

    # 1. Workload fidelity fails if cold_victim skipped Read or hot_burst was compacted
    _, _, _, _, bad_lanes = _healthy_scorecard_inputs()
    bad_lanes[2].read_tool_calls = 0
    bad_lanes[0].max_prompt_tokens = 40_000
    sc_fid = rw.evaluate_scorecard(baseline, start_m, end_m, samples, bad_lanes, 40.0, storm_start_ts=150.0)
    assert sc_fid["overall_pass"] is False
    assert not next(c for c in sc_fid["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # 2. Failed baseline scrape or empty SLO MUST NOT pass
    sc_empty_start = rw.evaluate_scorecard(baseline, {}, end_m, samples, lanes, 40.0, storm_start_ts=150.0)
    assert sc_empty_start["overall_pass"] is False
    assert not next(c for c in sc_empty_start["checks"] if c["name"] == "telemetry_valid")["ok"]

    _, _, empty_slo_end, empty_slo_samples, _ = _healthy_scorecard_inputs()
    empty_slo_end["slo"] = {"ttft_ms": {"count": 0, "p95": 0.0}, "max_itl_ms": {"count": 0, "max": 0.0}}
    empty_slo_samples[1].metrics = dict(empty_slo_end)
    sc_empty_slo = rw.evaluate_scorecard(baseline, start_m, empty_slo_end, empty_slo_samples, lanes, 40.0, storm_start_ts=150.0)
    assert sc_empty_slo["overall_pass"] is False
    assert not next(c for c in sc_empty_slo["checks"] if c["name"] == "telemetry_valid")["ok"]

    # 3. Early ITL spike in storm_samples that rolled off end_metrics' 300s window MUST STILL FAIL
    _, _, clean_end, spike_samples, _ = _healthy_scorecard_inputs()
    early_spike = dict(clean_end)
    early_spike["slo"] = {
        "ttft_ms": {"count": 5, "p50": 1_000.0, "p95": 4_000.0},
        "max_itl_ms": {"count": 5, "p95": 19_000.0, "max": 21_000.0},
    }
    spike_samples.insert(
        1,
        rw.MetricsSample(ts=160.0, elapsed_s=5.0, scrape_ms=15.0, health_ok=True, health_status=200, metrics=early_spike, metrics_ok=True),
    )
    sc_early = rw.evaluate_scorecard(baseline, start_m, clean_end, spike_samples, lanes, 400.0, storm_start_ts=150.0)
    assert sc_early["overall_pass"] is False
    assert not next(c for c in sc_early["checks"] if c["name"] == "decode_max_itl_no_20s_stall")["ok"]

    # 4. Seeded storm with 0 new prefix cache hits MUST FAIL workload fidelity
    _, _, zero_hit_end, _, _ = _healthy_scorecard_inputs()
    zero_hit_end["prefix_cache"] = {"hits": 10, "matched_tokens": 100_000, "hit_rate": 0.90}
    sc_no_hit = rw.evaluate_scorecard(baseline, start_m, zero_hit_end, samples, lanes, 40.0, storm_start_ts=150.0)
    assert sc_no_hit["overall_pass"] is False
    assert not next(c for c in sc_no_hit["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # 5. Zero storm turns or under-sized mid_decode/long_decode MUST FAIL workload fidelity
    _, _, _, _, warmup_only_lanes = _healthy_scorecard_inputs()
    warmup_only_lanes.append(
        rw.LaneResult("mid-68k", "s-mid", "mid_decode", "id4", "/tmp/4.jsonl", 51_000, target_total_tokens=68_000, expected_turns=2, storm_turns=[], tool_calls_observed=1, read_tool_calls=1, max_prompt_tokens=9_000, total_output_tokens=20)
    )
    sc_mid = rw.evaluate_scorecard(baseline, start_m, end_m, samples, warmup_only_lanes, 40.0, storm_start_ts=150.0)
    assert sc_mid["overall_pass"] is False
    assert not next(c for c in sc_mid["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # 6. Pre-storm warmup ITL outlier MUST NOT silently pass the strict 3s ITL gate
    _, w_start, w_end, w_samples, w_lanes = _healthy_scorecard_inputs()
    w_start["slo"] = {
        "window_s": 300.0,
        "ttft_ms": {"count": 4, "p50": 1_000.0, "p95": 3_000.0},
        "max_itl_ms": {"count": 4, "p95": 4_200.0, "max": 4_200.0},
    }
    w_end["slo"]["max_itl_ms"] = {"count": 19, "p95": 180.0, "max": 4_200.0}
    w_samples[0].ts = 150.0  # equals storm_start_ts -> must be excluded from storm_samples
    w_samples[1].metrics = dict(w_end)
    sc_warmup = rw.evaluate_scorecard(baseline, w_start, w_end, w_samples, w_lanes, 40.0, storm_start_ts=150.0)
    assert sc_warmup["overall_pass"] is False
    assert next(c for c in sc_warmup["checks"] if c["name"] == "decode_max_itl_no_20s_stall")["ok"] is False


def test_cleanup_isolates_timeout_and_refuses_prefix_collision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def flaky_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        if cmd == ["seatd", "stop", "seat-1"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=15.0)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(rw, "_run_cmd", flaky_run)
    rw.cleanup_seatd_seats(["seat-1", "seat-2"])
    assert ["seatd", "undeclare", "seat-1"] in calls
    assert ["seatd", "stop", "seat-2"] in calls
    assert ["seatd", "undeclare", "seat-2"] in calls

    # Collision refusal without --force-clean-prefix
    monkeypatch.setattr(rw, "_http_get_json", lambda *_a, **_k: (200, 5.0, {"status": "ok", "ready": True}))
    monkeypatch.setattr(rw, "_find_conflicting_seats", lambda names: [names[0]])
    rc = rw.main(["--model", "inkling", "--work-dir", str(tmp_path)])
    assert rc == 2


def test_chaos_scorecard_enforces_real_compact_cold_uncached_overlap_and_server_correlation(tmp_path: Path) -> None:
    """Chaos scorecard must reject fake compactions, cached 200K resumes, 20K subagents, non-overlapping runs, and mismatched server metrics."""
    # Verify real compact_boundary parsing from JSONL transcript
    tpath = tmp_path / "compact.jsonl"
    tpath.write_text(
        "\n".join(
            [
                json.dumps({
                    "type": "system",
                    "subtype": "compact_boundary",
                    "timestamp": "2026-12-02T03:00:10.000Z",
                    "compactMetadata": {"trigger": "manual", "preTokens": 195_000, "postTokens": 18_000},
                }),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    st = rw.parse_transcript_stats(tpath, after_iso="2026-12-02T03:00:00.000Z")
    assert st["compact_boundaries"] == 1
    assert st["compact_pre_tokens"] == 195_000

    baseline, start_m, end_m, samples, _ = _healthy_scorecard_inputs()
    start_m["total_requests"] = 10
    end_m["total_requests"] = 40
    end_m["total_prefill_tokens"] = 900_000
    end_m["total_decode_tokens"] = 10_000
    samples[1].ts = 170.0
    samples[1].metrics = dict(end_m)
    samples[1].metrics["active_decode_sessions"] = 3
    samples[1].metrics["prefilling_sessions"] = 2

    def _mk_chaos_lanes(*, compact_bounds=1, resume_uncached=150_000, sub_prompt=78_000, steady_overlap=True):
        s_end = 190.0 if steady_overlap else 155.0
        lanes = [
            rw.LaneResult(
                f"steady-{i}", f"s-st-{i}", "steady_gen", f"st{i}", "/tmp/st.jsonl", 41_000,
                target_total_tokens=115_000, expected_turns=4,
                storm_turns=[rw.TurnMetric(k, "storm", 150.0 + k * 5.0, s_end, 4_000.0, True) for k in range(4)],
                transcript_usage=[{"input_tokens": 500, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 110_000, "output_tokens": 400}],
                read_tool_calls=4, tool_calls_observed=4, max_prompt_tokens=110_500, total_output_tokens=1_200,
            )
            for i in range(1, 4)
        ]
        lanes.extend(
            rw.LaneResult(
                f"compact-{i}", f"s-cp-{i}", "compaction", f"cp{i}", "/tmp/cp.jsonl", 120_000,
                target_total_tokens=195_000, expected_turns=1,
                storm_turns=[rw.TurnMetric(0, "storm", 162.0, 180.0, 18_000.0, True)],
                compact_boundaries=compact_bounds, compact_pre_tokens=190_000, max_prompt_tokens=190_000,
            )
            for i in range(1, 5)
        )
        lanes.append(
            rw.LaneResult(
                "resume-200k-cold", "s-res", "cold_resume_200k", "res1", "/tmp/res.jsonl", 148_000,
                target_total_tokens=220_000, expected_turns=1,
                storm_turns=[rw.TurnMetric(0, "storm", 164.0, 195.0, 31_000.0, True)],
                transcript_usage=[{"input_tokens": resume_uncached, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 70_000, "output_tokens": 300}],
                read_tool_calls=1, tool_calls_observed=1,
                max_prompt_tokens=resume_uncached + 70_000,
                max_uncached_prompt_tokens=resume_uncached,
                total_uncached_input_tokens=resume_uncached,
                total_output_tokens=300,
            )
        )
        lanes.extend(
            rw.LaneResult(
                f"subagent-{i}", f"s-sub-{i}", "subagent", f"sub{i}", "/tmp/sub.jsonl", 0,
                target_total_tokens=80_000, inline_prompt_tokens=4_500, expected_turns=1,
                storm_turns=[rw.TurnMetric(0, "storm", 166.0, 178.0, 12_000.0, True)],
                transcript_usage=[{"input_tokens": 4_500, "cache_creation_input_tokens": 0, "cache_read_input_tokens": sub_prompt - 4_500, "output_tokens": 180}],
                read_tool_calls=1, tool_calls_observed=1,
                max_prompt_tokens=sub_prompt,
                max_uncached_prompt_tokens=4_500,
                total_uncached_input_tokens=4_500,
                total_output_tokens=180,
            )
            for i in range(1, 6)
        )
        return lanes

    # Valid chaos run passes every check
    sc_ok = rw.evaluate_scorecard(baseline, start_m, end_m, samples, _mk_chaos_lanes(), 50.0, storm_start_ts=150.0)
    assert sc_ok["overall_pass"] is True, [c for c in sc_ok["checks"] if not c["ok"]]

    # Fake compaction (0 compact_boundaries) MUST FAIL
    sc_no_cmp = rw.evaluate_scorecard(baseline, start_m, end_m, samples, _mk_chaos_lanes(compact_bounds=0), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_no_cmp["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # Cached 200K resume (low uncached tokens) MUST FAIL
    sc_cached = rw.evaluate_scorecard(baseline, start_m, end_m, samples, _mk_chaos_lanes(resume_uncached=10_000), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_cached["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # 20K subagent MUST FAIL
    sc_small_sub = rw.evaluate_scorecard(baseline, start_m, end_m, samples, _mk_chaos_lanes(sub_prompt=20_000), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_small_sub["checks"] if c["name"] == "workload_fidelity_verified")["ok"]

    # Non-overlapping steady decode MUST FAIL overlap check
    sc_no_ov = rw.evaluate_scorecard(baseline, start_m, end_m, samples, _mk_chaos_lanes(steady_overlap=False), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_no_ov["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Uncorrelated server metrics (too few decoded tokens on polled server) MUST FAIL correlation check
    bad_end = dict(end_m)
    bad_end["total_decode_tokens"] = start_m["total_decode_tokens"] + 50
    sc_uncorr = rw.evaluate_scorecard(baseline, start_m, bad_end, samples, _mk_chaos_lanes(), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_uncorr["checks"] if c["name"] == "server_traffic_correlated")["ok"]

    # Separate-sample decode/prefill peaks (never simultaneous in one sample) MUST FAIL overlap check
    sep_s1 = rw.MetricsSample(ts=160.0, elapsed_s=10.0, scrape_ms=10.0, health_ok=True, health_status=200, metrics={**end_m, "active_decode_sessions": 3, "prefilling_sessions": 0}, metrics_ok=True)
    sep_s2 = rw.MetricsSample(ts=170.0, elapsed_s=20.0, scrape_ms=10.0, health_ok=True, health_status=200, metrics={**end_m, "active_decode_sessions": 1, "prefilling_sessions": 2}, metrics_ok=True)
    sc_sep = rw.evaluate_scorecard(baseline, start_m, end_m, [samples[0], sep_s1, sep_s2], _mk_chaos_lanes(), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_sep["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Steady turns sitting strictly inside an idle gap between two burst turns MUST FAIL overlap check
    gap_lanes = _mk_chaos_lanes()
    for lr in gap_lanes:
        if lr.role == "steady_gen":
            lr.storm_turns = [rw.TurnMetric(k, "storm", 170.0, 175.0, 5_000.0, True) for k in range(4)]
        elif lr.role == "compaction":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 160.0, 165.0, 5_000.0, True)]
        elif lr.role in ("cold_resume_200k", "subagent"):
            lr.storm_turns = [rw.TurnMetric(0, "storm", 180.0, 185.0, 5_000.0, True)]
    sc_gap = rw.evaluate_scorecard(baseline, start_m, end_m, samples, gap_lanes, 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_gap["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Two steady seats overlapping DIFFERENT bursts (never >=2 on the same burst) MUST FAIL overlap check
    split_lanes = _mk_chaos_lanes()
    for lr in split_lanes:
        if lr.name == "steady-1":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 160.0, 164.0, 4_000.0, True)]
        elif lr.name == "steady-2":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 180.0, 184.0, 4_000.0, True)]
        elif lr.name == "steady-3":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 151.0, 154.0, 3_000.0, True)]
        elif lr.role == "compaction":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 160.0, 165.0, 5_000.0, True)]
        elif lr.role in ("cold_resume_200k", "subagent"):
            lr.storm_turns = [rw.TurnMetric(0, "storm", 180.0, 185.0, 5_000.0, True)]
    sc_split = rw.evaluate_scorecard(baseline, start_m, end_m, samples, split_lanes, 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_split["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Simultaneous decode+prefill sample taken BEFORE the first burst started MUST FAIL overlap check
    pre_burst_sample = rw.MetricsSample(ts=155.0, elapsed_s=5.0, scrape_ms=10.0, health_ok=True, health_status=200, metrics={**end_m, "active_decode_sessions": 3, "prefilling_sessions": 2}, metrics_ok=True)
    sc_pre = rw.evaluate_scorecard(baseline, start_m, end_m, [samples[0], pre_burst_sample], _mk_chaos_lanes(), 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_pre["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Non-overlapping steady turns (161-165 and 175-179) inside a 160-180 burst with sample at 170 MUST FAIL
    disjoint_steady = _mk_chaos_lanes()
    for lr in disjoint_steady:
        if lr.name == "steady-1":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 161.0, 165.0, 4_000.0, True)]
        elif lr.name == "steady-2":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 175.0, 179.0, 4_000.0, True)]
        elif lr.name == "steady-3":
            lr.storm_turns = [rw.TurnMetric(0, "storm", 151.0, 155.0, 4_000.0, True)]
        elif lr.role in ("compaction", "cold_resume_200k", "subagent"):
            lr.storm_turns = [rw.TurnMetric(0, "storm", 160.0, 180.0, 20_000.0, True)]
    sc_disjoint = rw.evaluate_scorecard(baseline, start_m, end_m, samples, disjoint_steady, 50.0, storm_start_ts=150.0)
    assert not next(c for c in sc_disjoint["checks"] if c["name"] == "chaos_concurrent_overlap_verified")["ok"]

    # Splice routing verification: matching vs mismatched server URL
    splice_cfg = tmp_path / "splice.toml"
    splice_cfg.write_text('[providers.inkling-tpu]\nbase_url = "http://127.0.0.1:8104/v1"\n', encoding="utf-8")
    ok_r, _ = legacy.verify_seatd_routing("claude-inkling-tpu--Inkling-2-Small", "http://127.0.0.1:8104", splice_toml_path=splice_cfg)
    bad_r, _ = legacy.verify_seatd_routing("claude-inkling-tpu--Inkling-2-Small", "http://127.0.0.1:9999", splice_toml_path=splice_cfg)
    assert ok_r is True and bad_r is False
    sc_bad_route = rw.evaluate_scorecard(
        baseline, start_m, end_m, samples, _mk_chaos_lanes(), 50.0, storm_start_ts=150.0, routing_verified=False, routing_detail="mismatch"
    )
    assert not next(c for c in sc_bad_route["checks"] if c["name"] == "server_traffic_correlated")["ok"]


def test_dry_run_exits_cleanly() -> None:
    rc = rw.main(["--model", "inkling", "--dry-run"])
    assert rc == 0


def test_client_timeout_env_scales_past_default_600s_stream_clamp() -> None:
    short_env = rw._client_timeout_env(300.0)
    assert short_env == {
        "API_TIMEOUT_MS": "600000",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "600000",
    }
    long_env = rw._client_timeout_env(2700.0)
    assert long_env == {
        "API_TIMEOUT_MS": "2700000",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "2700000",
        "API_FORCE_IDLE_TIMEOUT": "0",
    }


def test_warmup_concurrency_default_and_idle_boundary_helper() -> None:
    parsed = rw.parse_args(["--model", "inkling"])
    assert parsed.warmup_concurrency == 4
    assert rw._server_is_busy({"inflight_requests": 1, "message_window": {"scheduler_busy": False}}) is True
    assert rw._server_is_busy({"inflight_requests": 0, "message_window": {"scheduler_busy": True}}) is True
    assert rw._server_is_busy({
        "inflight_requests": 0,
        "pending_requests": 0,
        "active_decode_sessions": 0,
        "prefilling_sessions": 0,
        "message_window": {"scheduler_busy": False},
    }) is False


def test_spawn_client_omits_default_claude_config_dir_to_preserve_onboarding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[dict[str, object]] = []

    def fake_run(cmd: list[str], *, input_text: str | None = None, **_kw: object) -> subprocess.CompletedProcess[str]:
        assert cmd == ["seatd", "spawn", "--json"]
        assert input_text is not None
        captured.append(json.loads(input_text))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rw, "_run_cmd", fake_run)
    default_cfg = (Path.home() / ".claude").resolve()
    assert rw._spawn_client("seat-1", tmp_path, "m", "http://127.0.0.1:8118", "high", None, "id-1", "k", tmp_path / "claude", default_cfg)
    assert "CLAUDE_CONFIG_DIR" not in captured[-1]["env"]  # type: ignore[operator]

    custom_cfg = (tmp_path / "custom_claude_cfg").resolve()
    assert rw._spawn_client("seat-2", tmp_path, "m", "http://127.0.0.1:8118", "high", None, "id-2", "k", tmp_path / "claude", custom_cfg)
    assert captured[-1]["env"]["CLAUDE_CONFIG_DIR"] == str(custom_cfg)  # type: ignore[index]


def test_relative_read_path_counts_as_the_assigned_file(tmp_path):
    work_dir = tmp_path / "work"
    expected = work_dir / "src" / "pkg" / "loop.py"
    assert rw._read_targets("src/pkg/loop.py", expected, work_dir)
    assert rw._read_targets("./src/pkg/../pkg/loop.py", expected, work_dir)
    assert rw._read_targets(str(expected), expected, work_dir)
    assert not rw._read_targets("src/pkg/other.py", expected, work_dir)
    assert not rw._read_targets(None, expected, work_dir)
