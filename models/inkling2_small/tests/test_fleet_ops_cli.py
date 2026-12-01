"""Exercise the fleet operations commands with real serving components."""

import io
import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from models.inkling2_small.serving import fleet_ops_cli, prefix_fleet_router
from models.inkling2_small.serving.compact_snapshot_and_autopin import AutoSystemPrefixDetectorV3
from models.inkling2_small.serving.flight_recorder import ServingFlightRecorderV3
from models.inkling2_small.serving.session_checkpoint_bundle import CrossUpgradeWarmStateBundleV3


def _run(*args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    code = fleet_ops_cli.run_fleet_ops_command(args, stdout=out, stderr=err, **kwargs)
    return code, out.getvalue(), err.getvalue()


def test_dispatch_uses_only_the_first_nonempty_argument():
    assert fleet_ops_cli.OPS_SUBCOMMANDS == (
        "gateway", "e2e-check", "inspect-incident", "warm-state-info", "simulate-capacity",
    )
    for command in fleet_ops_cli.OPS_SUBCOMMANDS:
        assert fleet_ops_cli.is_ops_subcommand(["", command, "--help"])
    for args in ([], [""], ["--model", "gateway"], [" ", "gateway"], ["gate"]):
        assert not fleet_ops_cli.is_ops_subcommand(args)


def test_help_uses_the_requested_output_stream(capsys):
    code, out, err = _run("", "gateway", "--help")
    assert code == 0
    assert "--replica NAME=URL" in out
    assert not err
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("replicas", [
    [], ["missing-equals"], ["=http://a"], ["a="], ["a=not-a-url"], ["a=http://[::1"],
    ["a=http://a?not-a-base"], ["a=http://a", "a=http://b"],
])
def test_invalid_replica_configuration_never_starts_the_gateway(replicas):
    args = [arg for spec in replicas for arg in ("--replica", spec)]

    def no_server(*args, **kwargs):
        pytest.fail("invalid configuration started the gateway")

    code, out, err = _run("gateway", *args, uvicorn_run_fn=no_server)
    assert code == 2
    assert "--replica" in err
    assert not out


def test_gateway_seeds_routing_and_enforces_the_configured_key(monkeypatch):
    from models.inkling2_small.serving import fleet_proxy_gateway

    def upstream_transport(client, httpx):
        async def request(url, path, body, headers, stream):
            return fleet_proxy_gateway.UpstreamResponse(200, {}, json_body={"upstream": url})

        return request

    monkeypatch.setattr(fleet_proxy_gateway, "_default_transport", upstream_transport)

    def serve(app, *, host, port):
        assert (host, port) == ("0.0.0.0", 8104)
        with TestClient(app) as client:
            assert client.get("/health").json()["healthy_replicas"] == 2
            assert client.get("/v1/models").status_code == 401
            response = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
            assert response.status_code == 200
            assert response.json()["upstream"] in {"http://a", "http://b"}

    assert _run(
        "gateway", "--replica", "left=http://a/", "--replica", "right=http://b",
        "--poll-interval-s", "0", "--api-key", "test-key", uvicorn_run_fn=serve,
    ) == (0, "", "")


def test_gateway_polls_inside_lifespan_and_routes_around_draining_replica(monkeypatch):
    fetched = Event()
    probes = []

    async def fetch(url, timeout):
        probes.append(url)
        if url == "http://b/health":
            fetched.set()
            return 200, {"status": "ok"}
        return 503, {"status": "draining"}

    monkeypatch.setattr(prefix_fleet_router, "_default_fetch", fetch)

    def serve(app, *, host, port):
        assert (host, port) == ("127.0.0.1", 8110)
        assert not probes
        with TestClient(app) as client:
            assert fetched.wait(timeout=5)
            health = client.get("/health").json()
            assert health["healthy_replicas"] == 1
            assert health["draining_replicas"] == 1

    assert _run(
        "gateway", "--host", "127.0.0.1", "--port", "8110",
        "--replica", "left=http://a", "--replica", "right=http://b",
        "--candidate-url", "https://candidate", "--poll-interval-s", "10",
        "--max-failover-attempts", "0", uvicorn_run_fn=serve,
    ) == (0, "", "")


def test_default_e2e_check_runs_both_real_offline_suites():
    code, out, err = _run("e2e-check", "--json", "--num-agents", "2")
    assert (code, err) == (0, ""), out
    report = json.loads(out)
    assert report["passed"] is True
    assert set(report["suites"]) == {"lifecycle", "fleet"}
    assert report["suites"]["lifecycle"]["summary_metrics"]["num_agents"] == 2
    for suite in report["suites"].values():
        assert suite["phases"]
        assert all(phase["passed"] for phase in suite["phases"])


def test_e2e_check_emits_only_the_selected_markdown_suite():
    code, out, err = _run("e2e-check", "--suite", "lifecycle")
    assert (code, err) == (0, ""), out
    assert "# Multi-wave serving lifecycle" in out
    assert "**PASS**" in out
    assert "# Full-fleet control-plane verification" not in out


def test_e2e_check_reports_failed_phase_and_exits_nonzero(monkeypatch):
    from models.inkling2_small.serving import gateway_hedged_handoff_e2e as fleet

    def fail_upgrade(*args):
        raise ValueError("synthetic upgrade failure")

    monkeypatch.setattr(fleet, "_cross_upgrade_phase", fail_upgrade)
    code, out, err = _run("e2e-check", "--suite", "fleet", "--json")
    assert (code, err) == (1, ""), out
    report = json.loads(out)
    assert report["passed"] is False
    assert set(report["suites"]) == {"fleet"}
    failed, = [phase for phase in report["suites"]["fleet"]["phases"] if not phase["passed"]]
    assert failed["phase"] == "cross_upgrade"
    assert "synthetic upgrade failure" in failed["detail"]


def test_inspect_incident_verifies_crc_and_reports_redacted_evidence(tmp_path):
    recorder = ServingFlightRecorderV3()
    for _ in range(20):
        recorder.record("cache_evict")
    recorder.record("request_admit", prompt="synthetic private prompt")
    path = tmp_path / "incident.json"
    path.write_bytes(recorder.export_incident_bundle())

    code, out, err = _run("inspect-incident", str(path), "--json")
    assert (code, err) == (0, ""), out
    report = json.loads(out)
    assert report["version"] == 1
    assert len(report["events"]) == 21
    assert report["stats"]["redacted_field_attempts"] == 1
    assert "synthetic private prompt" not in out

    code, out, err = _run("inspect-incident", str(path))
    assert (code, err) == (0, ""), out
    for evidence in (
        "version: 1", report["crc32_hex"], "events: 21", "redacted_field_attempts: 1",
        "CACHE_THRASH_STORM", "critical",
    ):
        assert evidence in out

    report["stats"]["redacted_field_attempts"] = 42
    path.write_text(json.dumps(report), encoding="utf-8")
    code, out, err = _run("inspect-incident", str(path), "--json")
    assert code == 1
    assert not out
    assert "CRC32" in err


@pytest.mark.parametrize("command", ["inspect-incident", "warm-state-info"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_or_corrupt_bundle_fails_without_printing_a_summary(tmp_path, command, corrupt):
    path = tmp_path / "bundle"
    if corrupt:
        path.write_bytes(b"not a serving bundle")
    code, out, err = _run(command, str(path))
    assert code == 1
    assert not out
    assert err


def test_warm_state_checks_hmac_without_printing_secrets_or_tokens(tmp_path, monkeypatch):
    detector = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    detector.observe(
        [{"role": "system", "content": "warm prefix"}],
        prompt_tokens=(10701, 10702, 10703), prefix_token_len=3,
    )
    path = tmp_path / "warm-state"
    secret = "synthetic-signing-secret"
    CrossUpgradeWarmStateBundleV3.save_file(path, auto_pin_detector=detector, hmac_secret=secret.encode())
    args = ("warm-state-info", str(path), "--hmac-secret-env", "TEST_WARM_STATE_HMAC")

    monkeypatch.setenv("TEST_WARM_STATE_HMAC", secret)
    code, out, err = _run(*args)
    assert (code, err) == (0, ""), out
    assert dict(line.split(": ") for line in out.splitlines()) == {
        "pins_restored": "1", "turn_entries_restored": "0",
        "tenant_spans_restored": "0", "total_tokens_restored": "3",
    }

    for wrong_key in ("synthetic-wrong-key", "", None):
        if wrong_key is None:
            monkeypatch.delenv("TEST_WARM_STATE_HMAC")
        else:
            monkeypatch.setenv("TEST_WARM_STATE_HMAC", wrong_key)
        code, out, err = _run(*args)
        assert code == 3
        assert not out
        assert "HMAC" in err and "synthetic" not in err

    assert _run("warm-state-info", str(path))[0] == 3


def test_warm_state_accepts_unsigned_bundle_without_a_key(tmp_path):
    from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
    from models.inkling2_small.serving.turn_continuity import TurnTranscriptTokenCache

    path = tmp_path / "warm-state"
    CrossUpgradeWarmStateBundleV3.save_file(path)
    code, out, err = _run("warm-state-info", str(path))
    assert (code, err) == (0, "")
    assert "total_tokens_restored: 0" in out

    # Also verify non-zero turns and spans are counted accurately by warm-state-info!
    turns = TurnTranscriptTokenCache()
    turns.record_completed_turn(
        [{"role": "user", "content": "hi"}], {"role": "assistant", "content": "yo"},
        (21, 49), (121, 9), 199,
    )
    corpus = SharedRepoSpanCorpusV3(chunk_size=16, overlap=0)
    corpus.ingest_tokens("tenant-a", [10, 11, 12, 13, 14])
    populated = tmp_path / "warm-state-full"
    CrossUpgradeWarmStateBundleV3.save_file(
        populated, turn_token_cache=turns, repo_span_corpus=corpus,
    )
    code2, out2, err2 = _run("warm-state-info", str(populated))
    assert (code2, err2) == (0, ""), out2
    counts = dict(line.split(": ") for line in out2.splitlines())
    assert counts["turn_entries_restored"] == "2"
    assert counts["tenant_spans_restored"] == "1"
    assert counts["total_tokens_restored"] == "12"
    assert _run("gateway", "--replica", "a=http://a", "--poll-interval-s", "-1")[0] == 2


def test_e2e_check_governance_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "governance", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"governance"}
    assert len(payload["suites"]["governance"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "governance")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Waves 11–17 governance verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_waves_16_18_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "waves16-18", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"waves16-18"}
    assert len(payload["suites"]["waves16-18"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "waves16-18")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Waves 16–18 runtime verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_waves_19_20_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "waves19-20", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"waves19-20"}
    assert len(payload["suites"]["waves19-20"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "waves19-20")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Waves 19–20 Verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_wave_21_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "wave21", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"wave21"}
    assert len(payload["suites"]["wave21"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "wave21")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Wave 21 protocol and Spot evacuation verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_waves_22_23_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "waves22-23", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"waves22-23"}
    assert len(payload["suites"]["waves22-23"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "waves22-23")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Waves 22–23 Verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_wave_24_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "wave24", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"wave24"}
    assert len(payload["suites"]["wave24"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "wave24")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Wave 24 CPU verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_wave_25_suite_runs_and_emits_json_and_markdown():
    code, out, err = _run("e2e-check", "--suite", "wave25", "--json")
    assert (code, err) == (0, ""), out
    payload = json.loads(out)
    assert payload["passed"] is True
    assert set(payload["suites"]) == {"wave25"}
    assert len(payload["suites"]["wave25"]["phases"]) == 4

    code_md, out_md, err_md = _run("e2e-check", "--suite", "wave25")
    assert (code_md, err_md) == (0, ""), out_md
    assert "# Wave 25 CPU verification" in out_md
    assert "**PASS**" in out_md


def test_e2e_check_wave_26_and_wave_27_suites_run_and_emit_json_and_markdown():
    for suite, heading in (("wave26", "# Wave 26 CPU verification"), ("wave27", "# Wave 27 CPU verification")):
        code, out, err = _run("e2e-check", "--suite", suite, "--json")
        assert (code, err) == (0, ""), out
        payload = json.loads(out)
        assert payload["passed"] is True
        assert set(payload["suites"]) == {suite}
        assert len(payload["suites"][suite]["phases"]) == 4

        code_md, out_md, err_md = _run("e2e-check", "--suite", suite)
        assert (code_md, err_md) == (0, ""), out_md
        assert heading in out_md
        assert "**PASS**" in out_md


def test_simulate_capacity_subcommand_emits_json_markdown_and_rejects_bad_trace(tmp_path):
    code, out, err = _run("simulate-capacity", "--preset", "coding-swarm-16", "--seed", "7", "--json")
    assert (code, err) == (0, ""), out
    study = json.loads(out)
    assert study["recommended_config"] is not None
    assert len(study["ranked_reports"]) == 4

    code_md, out_md, err_md = _run("simulate-capacity", "--preset", "mixed-interactive-64", "--seed", "7")
    assert (code_md, err_md) == (0, ""), out_md
    assert "recommended_config:" in out_md

    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text("{not-json}\n", encoding="utf-8")
    code_bad, out_bad, err_bad = _run("simulate-capacity", "--trace", str(bad_trace))
    assert code_bad == 1
    assert not out_bad
    assert "simulate-capacity:" in err_bad


def test_cython_translates_fleet_ops_cli(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "fleet_ops_cli.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(fleet_ops_cli.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
