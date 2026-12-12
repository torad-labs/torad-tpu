# cython: annotation_typing=False
"""Verify fleet control and warm-state continuity without sockets or TPU hardware.

Only the inference transport, clocks, and KV-engine callbacks are simulated.
The ASGI gateway and serving policies run their production implementations.
"""

from __future__ import annotations

import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi.testclient import TestClient

from torad_tpu.fleet.shadow import CanaryShadowGateV3, ShadowComparisonSample
from torad_tpu.cache.prefix.snapshots import AutoSystemPrefixDetectorV3
from torad_tpu.engine.compilation.manifest import (
    ABIEnvironmentSpec,
    WarmupCoverageAuditorV3,
    XLAShapeDescriptor,
)
from torad_tpu.cache.prefix.dedup import IntraSessionBlockDeduplicatorV3
from tools.fleet_ops.gateway import UpstreamResponse, build_fleet_gateway_app
from tools.fleet_ops.prefix import BoundedLoadConsistentHashRingV3
from torad_tpu.cache.prefix.replay import BackgroundPrefixPinReplayerV3
from torad_tpu.engine.speculation.spans import SharedRepoSpanCorpusV3
from tools.fleet_ops.hedging import TailLatencyHedgerAndBreakerV3
from torad_tpu.engine.sessions.checkpoint import CrossUpgradeWarmStateBundleV3
from tools.fleet_ops.autoscale import ReplicaPoolEntry, SpotFleetAutoscalerV3
from torad_tpu.cache.transcript.continuity import TurnTranscriptTokenCache


_CHAT = "/v1/chat/completions"
_ROUTED = "x-torad-routed-replica"
_ANCHOR = "anchor"
_LOW_SPOT = "spot-low-kv"
_HIGH_SPOT = "spot-high-kv"
_STABLE = (_ANCHOR, _LOW_SPOT, _HIGH_SPOT)
_CANDIDATE = "http://candidate"
_REPLY = "synthetic reply"
_SSE_CHUNKS = (b'data: {"choices":[{"delta":{"content":"synthetic reply"}}]}\n\n', b"data: [DONE]\n\n")


@dataclass(frozen=True)
class FleetE2EPhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class FullFleetVerificationReportV3:
    passed: bool
    phases: tuple[FleetE2EPhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


@dataclass
class _Clock:
    now: float = 100.0

    def __call__(self) -> float:
        return self.now


def _require(condition: bool, detail: str) -> None:
    # Verification remains active under python -O.
    if not condition:
        raise AssertionError(detail)


def _gateway_phase(seed: int, clock: _Clock) -> dict[str, Any]:
    urls = {replica: f"http://{replica}" for replica in _STABLE}
    preempted: set[str] = set()
    candidate_failing = False
    gate = CanaryShadowGateV3(shadow_sample_rate=1.0, min_samples_per_stage=2, clock=clock)

    async def stream_reply() -> AsyncIterator[bytes]:
        for chunk in _SSE_CHUNKS:
            yield chunk

    def reply(url: str) -> UpstreamResponse:
        if url in preempted:
            return UpstreamResponse(503, {}, {"error": {"message": "Spot preemption"}})
        if url == _CANDIDATE and candidate_failing:
            return UpstreamResponse(500, {}, {"error": {"message": "candidate unavailable"}})
        return UpstreamResponse(200, {}, {"choices": [{"message": {"content": _REPLY}}]})

    async def transport(url, path, body, headers, stream) -> UpstreamResponse:
        result = reply(url)
        if stream and result.status_code == 200:
            return UpstreamResponse(200, {"content-type": "text/event-stream"}, sse_stream=stream_reply())
        return result

    app = build_fleet_gateway_app(
        urls, ring=BoundedLoadConsistentHashRingV3(clock=clock),
        canary_gate=gate, candidate_url=_CANDIDATE, upstream_transport_fn=transport,
        clock_fn=clock,
    )
    # Find inputs for both Spot replicas via public routing, not a copy of the hash.
    bodies: dict[str, dict[str, Any]] = {}
    with TestClient(app) as client:
        initial = client.get("/health").json()
        _require(initial["healthy_replicas"] == 3, "Expected three healthy stable replicas")
        for i in range(64):
            body = {"messages": [{"role": "user", "content": f"prefix {seed}/{i}"}]}
            response = client.post(_CHAT, json=body)
            response.raise_for_status()
            bodies.setdefault(response.headers[_ROUTED], body)
            if _LOW_SPOT in bodies and _HIGH_SPOT in bodies:
                break
        _require(_LOW_SPOT in bodies and _HIGH_SPOT in bodies, "No routes found for both Spot replicas")
        low_body, high_body = bodies[_LOW_SPOT], bodies[_HIGH_SPOT]
        followup = {"messages": [
            *low_body["messages"], {"role": "assistant", "content": _REPLY},
            {"role": "user", "content": "next turn"},
        ]}
        prefix_sticky = client.post(_CHAT, json=followup).headers.get(_ROUTED) == _LOW_SPOT
        session_headers = {"x-torad-session-id": f"session-{seed}"}
        first = client.post(_CHAT, json=low_body, headers=session_headers)
        second = client.post(_CHAT, json=high_body, headers=session_headers)
        session_sticky = first.is_success and second.is_success and first.headers[_ROUTED] == second.headers[_ROUTED]
        _require(prefix_sticky and session_sticky, "Prefix or explicit session changed replica")

        preempted.add(urls[_LOW_SPOT])
        with client.stream("POST", _CHAT, json={**low_body, "stream": True}) as response:
            sse_rescued = (
                response.status_code == 200 and response.headers.get(_ROUTED) in (_ANCHOR, _HIGH_SPOT)
                and response.headers["content-type"].startswith("text/event-stream")
                and response.read() == b"".join(_SSE_CHUNKS)
            )
        preempted.add(urls[_HIGH_SPOT])
        response = client.post(_CHAT, json=high_body)
        json_rescued = (
            response.status_code == 200 and response.headers.get(_ROUTED) == _ANCHOR
            and response.json()["choices"][0]["message"]["content"] == _REPLY
        )
        after_rescue = client.get("/metrics").json()
        _require(sse_rescued and json_rescued and after_rescue["spot_503_rescues"] == 2,
                 "Both Spot 503s must be rescued without exposing an error or partial response")
        draining = tuple(replica for replica in _STABLE if after_rescue["ring"]["replicas"][replica]["draining"])
        _require(draining == (_LOW_SPOT, _HIGH_SPOT), "Gateway did not cordon both preempted replicas")

        # The gateway reports live 5xx to the gate. Paired shadow evidence is
        # supplied by the shadow caller, not inferred from successful live traffic.
        stages = [initial["canary_stage"]]

        def compare_shadow(request_id: str) -> None:
            _require(gate.try_acquire_shadow_slot(request_id), "No shadow slot was admitted")
            try:
                baseline = reply(urls[_ANCHOR])
                candidate = reply(_CANDIDATE)
                matches = baseline.json_body == candidate.json_body
                gate.record_shadow_comparison(ShadowComparisonSample(
                    request_id, clock(), True, baseline.status_code, candidate.status_code,
                    10.0, 10.0, 5.0, 2, 2, 2 if matches else 0,
                ))
            finally:
                gate.release_shadow_slot()

        gate.record_probe_results(total_probes=1, passed_probes=int(reply(_CANDIDATE).status_code == 200))
        stages.append(client.get("/health").json()["canary_stage"])
        for stage in ("canary_10pct", "canary_50pct"):
            for sample in range(2):
                compare_shadow(f"{stage}/{sample}")
            stages.append(client.get("/health").json()["canary_stage"])
        _require(stages == ["probing", "shadow", "canary_10pct", "canary_50pct"],
                 f"Canary skipped or stalled at {stages}")

        # Discover one live canary request and repeat it so each 5xx reaches the gate.
        for i in range(64):
            cohort_body = {**low_body, "user": f"canary-{seed}/{i}"}
            response = client.post(_CHAT, json=cohort_body)
            response.raise_for_status()
            if response.headers.get(_ROUTED) == "canary":
                break
        else:
            raise AssertionError("No live request reached the candidate")
        candidate_failing = True
        for _ in range(5):
            response = client.post(_CHAT, json=cohort_body)
            _require(response.status_code == 200 and response.headers.get(_ROUTED) == _ANCHOR,
                     "Candidate 5xx did not transparently fall back to stable")
        canary = client.get("/metrics").json()["canary"]
        stages.append(client.get("/health").json()["canary_stage"])
        _require(stages[-1] == "rolled_back" and canary["reason"] == "candidate_5xx_rate",
                 f"Candidate 5xx did not cause rollback: {canary['reason']}")
        response = client.post(_CHAT, json=cohort_body)
        _require(response.status_code == 200 and response.headers.get(_ROUTED) == _ANCHOR
                 and client.get("/metrics").json()["canary_routed"] == 6,
                 "A rolled-back candidate still received traffic")

    return {
        "prefix_sticky": prefix_sticky, "session_sticky": session_sticky,
        "spot_503_rescues": after_rescue["spot_503_rescues"], "sse_rescued": sse_rescued,
        "json_rescued": json_rescued, "draining_replicas": draining,
        "canary_stages": tuple(stages), "canary_rollback_reason": canary["reason"],
    }


def _fleet_control_phase(clock: _Clock, draining: tuple[str, ...]) -> dict[str, Any]:
    hedger = TailLatencyHedgerAndBreakerV3(
        clock=clock, failure_threshold=3, open_cooldown_s=15.0, burst_capacity=2.0,
    )
    for _ in range(3):
        hedger.plan_hedge(_HIGH_SPOT, None)
        stalled = hedger.record_outcome(_HIGH_SPOT, ok=False, timed_out=True)
    _require(stalled.state == "open" and not hedger.is_replica_available(_HIGH_SPOT),
             "Repeated first-byte timeouts did not eject the stalled Spot replica")
    clock.now = stalled.open_until
    admitted = hedger.is_replica_available(_HIGH_SPOT)
    probing = hedger.stats()["replicas"][_HIGH_SPOT]
    second_admitted = hedger.is_replica_available(_HIGH_SPOT)
    _require(admitted and not second_admitted and probing["half_open_in_flight"],
             "An ejected replica must allow exactly one in-flight recovery probe")
    recovered = hedger.record_outcome(_HIGH_SPOT, ok=True, ttft_ms=10)
    _require(recovered.state == "closed" and hedger.is_replica_available(_HIGH_SPOT),
             "Successful recovery probe did not close the circuit")

    # Spend the configured initial burst before measuring the sustained cap.
    for _ in range(2):
        plan = hedger.plan_hedge(_ANCHOR, _HIGH_SPOT)
        _require(plan.should_hedge and hedger.try_fire_scheduled_hedge(_HIGH_SPOT),
                 "Expected to be able to spend the initial hedge credit")
    before = hedger.stats()
    for _ in range(200):
        plan = hedger.plan_hedge(_ANCHOR, _HIGH_SPOT)
        if plan.should_hedge:
            _require(not hedger.try_fire_scheduled_hedge(_HIGH_SPOT, first_byte_received=True),
                     "A hedge fired after the first response byte")
            _require(hedger.try_fire_scheduled_hedge(_HIGH_SPOT), "Scheduled hedge was not admitted")
    after = hedger.stats()
    fired = after["hedges_fired"] - before["hedges_fired"]
    primaries = after["primary_requests"] - before["primary_requests"]
    _require(0 < fired * 20 <= primaries, f"Hedge budget spent {fired} on {primaries} primary requests")

    scaler = SpotFleetAutoscalerV3(min_replicas=2, max_replicas=3, clock=clock)
    fleet = [
        ReplicaPoolEntry(
            replica_id=replica, is_spot=replica != _ANCHOR, healthy=True,
            draining=replica in draining, active_decode_sessions=0, pending_requests=0,
            uncached_prefill_backlog_tokens=0, p95_itl_ms=0, idle_seconds=240,
            unique_parked_turns=int(replica != _ANCHOR), unique_kv_pages=pages,
        )
        for replica, pages in zip(_STABLE, (0, 4, 32))
    ]
    emergency = scaler.recommend(fleet)
    _require(emergency.action == "emergency_spot_replace" and emergency.spot_replicas_to_add == 1
             and set(emergency.replicas_to_cordone) == set(draining)
             and {(handoff.victim_replica_id, handoff.target_replica_id) for handoff in emergency.drain_plan}
             == {(replica, _ANCHOR) for replica in draining},
             "Autoscaler did not replace missing capacity and hand draining KV to the anchor")
    scaler.acknowledge_scale_action(emergency)

    # The harness next observes a healthy, idle fleet after capacity is restored.
    idle = scaler.recommend([replace(replica, draining=False) for replica in fleet])
    _require(idle.action == "scale_down" and idle.replicas_to_cordone == (_LOW_SPOT,)
             and len(idle.drain_plan) == 1 and idle.drain_plan[0].estimated_pages_to_ship == 4,
             "Idle scale-down did not select the Spot replica with the least unique KV")
    return {
        "circuit_states": (stalled.state, probing["state"], recovered.state),
        "recovery_probes": int(admitted) + int(second_admitted),
        "hedge_fraction": fired / primaries, "hedges_fired": fired,
        "emergency_action": emergency.action, "idle_action": idle.action,
        "retired_replica": idle.replicas_to_cordone[0],
    }


def _replay_pin(queue: tuple[tuple[str, tuple[int, ...]], ...]) -> dict[str, Any]:
    slice_size = 4
    replayer = BackgroundPrefixPinReplayerV3(page_size=8, slice_tokens=slice_size)
    for name, tokens in queue:
        replayer.enqueue(name, tokens)
    slots: dict[str, tuple[tuple[int, ...], int]] = {}
    pinned: dict[str, tuple[int, ...]] = {}

    def open_slot(session: str, ids: list[int]) -> int:
        _require(not slots, "Replay tried to take more than one KV slot")
        slots[session] = (tuple(ids), 0)
        return 0

    def advance(session: str, budget: int) -> int:
        ids, cursor = slots[session]
        cursor = min(len(ids), cursor + budget)
        slots[session] = (ids, cursor)
        return cursor

    def finish(session: str, name: str, ids: tuple[int, ...]) -> None:
        _require(slots.pop(session) == (ids, len(ids)), "Replay pinned an incomplete or different prefix")
        pinned[name] = ids

    def abort(session: str) -> None:
        del slots[session]

    def tick(pending: int = 0):
        return replayer.step_once(
            open_replay_fn=open_slot, advance_chunk_fn=advance, finalize_pin_fn=finish,
            abort_replay_fn=abort, pending_requests=pending,
        )

    first = tick()
    _require(first.tokens_advanced == slice_size and not first.completed_and_pinned,
             "Replay did not stop at the first slice boundary")
    interrupted = tick(pending=1)
    _require(interrupted.aborted_for_foreground and interrupted.tokens_advanced == 0
             and not slots and not pinned and not tick(pending=1).ran,
             "Foreground arrival must release the slot, with replay paused until idle")

    name, ids = queue[0]
    slices = []
    for offset in range(0, len(ids), slice_size):
        step = tick()
        slices.append(step.tokens_advanced)
        _require(step.job_id == first.job_id and step.tokens_advanced == min(slice_size, len(ids) - offset),
                 "Interrupted replay did not resume the same prefix from a clean slot in bounded slices")
    _require(pinned == {name: ids} and not slots and not tick().ran,
             "Replay did not finalize precisely the imported pin")
    stats = replayer.stats()
    return {
        "pins_replayed": stats["jobs_completed"], "foreground_aborts": stats["foreground_aborts"],
        "replay_slices_after_abort": tuple(slices),
    }


def _cross_upgrade_phase(root: Path, seed: int, clock: _Clock) -> dict[str, Any]:
    abi_v1 = ABIEnvironmentSpec("0.8.0", 4, "int4", "default", False, 0, 64, "0" * 64)
    abi_v2 = replace(abi_v1, jax_version="0.9.0", global_kv_mode="bf16")
    shape = XLAShapeDescriptor("prefill", batch_bucket=1, q_len=16, page_bucket=64)
    old = WarmupCoverageAuditorV3(abi_v1, [shape])
    old.mark_warm(shape, compile_ms=12.0)
    manifest = root / "xla-manifest.json"
    old.save_manifest(manifest)
    compatible = WarmupCoverageAuditorV3(abi_v1, [shape]).load_and_reconcile_manifest(manifest)
    new = WarmupCoverageAuditorV3(abi_v2, [shape])
    stale = new.load_and_reconcile_manifest(manifest)
    _require(compatible["restored_shapes"] == 1 and stale["crc_valid"] and not stale["abi_matched"]
             and stale["restored_shapes"] == 0 and new.coverage_report()["essential_warm"] == 0,
             "A valid XLA manifest must restore only under its original ABI")

    pins = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    turns = TurnTranscriptTokenCache(clock=clock)
    repo = SharedRepoSpanCorpusV3(chunk_size=16, overlap=4, clock=clock)
    system = [{"role": "system", "content": "Keep the project's context."}]
    pin_ids = tuple(random.Random(seed).sample(range(100, 1000), 11))
    pin = pins.observe(system, prompt_tokens=pin_ids, prefix_token_len=len(pin_ids))
    _require(pin is not None, "v1 auto-pin detector did not learn the prefix")
    prompt = [*system, {"role": "user", "content": "Read the docs."}]
    assistant = {"role": "assistant", "content": "The docs are ready."}
    transcript = [*prompt, assistant]
    turns.record_completed_turn(prompt, assistant, pin_ids + (43,), (52, 53), 54)
    repo_ids = list(range(1000, 1016))
    repo.ingest_tokens("demo-repo", repo_ids)

    bundle = root / "portable-warm-state.bin"
    key = b"synthetic-harness-signing-key"
    CrossUpgradeWarmStateBundleV3.save_file(
        bundle, auto_pin_detector=pins, turn_token_cache=turns, repo_span_corpus=repo, hmac_secret=key,
    )
    new_pins = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    new_turns = TurnTranscriptTokenCache(clock=clock)
    new_repo = SharedRepoSpanCorpusV3(chunk_size=16, overlap=4, clock=clock)
    destinations = dict(auto_pin_detector=new_pins, turn_token_cache=new_turns, repo_span_corpus=new_repo)
    try:
        CrossUpgradeWarmStateBundleV3.load_file(bundle, hmac_secret=b"wrong-test-key", **destinations)
    except PermissionError:
        _require(not new_pins.pinned and new_turns.stats()["entries"] == 0
                 and new_repo.stats()["total_chunks"] == 0,
                 "Failed authentication changed the destination caches")
    else:
        raise AssertionError("Portable state accepted a bundle with the wrong HMAC key")
    restored = CrossUpgradeWarmStateBundleV3.load_file(bundle, hmac_secret=key, **destinations)

    _require(restored.turn_entries_restored == 2
             and new_turns.encode_with_continuity(None, transcript) == [*pin_ids, 43, 52, 53, 54],
             "v2 did not reuse the exact cached transcript tokens")
    _require(restored.tenant_spans_restored == 1
             and list(new_repo.propose_continuation("demo-repo", repo_ids[:4], draft_k=2).tokens) == repo_ids[4:6]
             and new_repo.propose_continuation("other-repo", repo_ids[:4], draft_k=2).valid_len == 0,
             "Portable repo spans did not restore with tenant isolation")
    _require(restored.pins_restored == 1 and restored.replay_pin_queue == ((pin.name, pin_ids),)
             and new_pins.pinned == {pin.prefix_hash},
             "v2 did not restore the learned auto-pin and exact replay tokens")
    replay = _replay_pin(restored.replay_pin_queue)

    # Roughly 4K tokens at the deduplicator's character-per-token estimate.
    output = "row: 0123456789\n" * 1024
    original = {"role": "tool", "tool_call_id": "read-first", "content": output}
    duplicate = {**original, "tool_call_id": "read-again"}
    followup = {"role": "user", "content": "Continue from these results."}
    messages = [*transcript, original, duplicate, followup]
    dedup = IntraSessionBlockDeduplicatorV3(preserve_recent_messages=1).deduplicate_messages(messages)
    _require(len(dedup.elided_blocks) == 1 and dedup.chars_saved > 0
             and dedup.messages[:-2] == messages[:-2] and dedup.messages[-1] == followup
             and dedup.messages[-2]["tool_call_id"] == duplicate["tool_call_id"]
             and len(dedup.messages[-2]["content"]) < len(output)
             and "read-first" in dedup.messages[-2]["content"],
             "Tool output elision changed prefix order or failed to retain the original result")
    return {
        "abi_matched": stale["abi_matched"], "wrong_hmac_rejected": True,
        "turns_restored": restored.turn_entries_restored, "spans_restored": restored.tenant_spans_restored,
        "pins_restored": restored.pins_restored, **replay,
        "tool_blocks_elided": len(dedup.elided_blocks), "tool_chars_saved": dedup.chars_saved,
    }


class FullFleetControlPlaneHarnessV3:
    """Run three linked scenarios synchronously; only report timing is wall-clock."""

    def __init__(self, *, work_dir: Path | str | None = None, seed: int = 7):
        self.work_dir = None if work_dir is None else Path(work_dir)
        self.seed = seed

    def run_all_phases(self) -> FullFleetVerificationReportV3:
        started = time.perf_counter()
        clock = _Clock()
        phases: list[FleetE2EPhaseResult] = []

        def run(phase, check, *args):
            try:
                result = FleetE2EPhaseResult(phase, True, check(*args))
            except Exception as exc:
                result = FleetE2EPhaseResult(phase, False, {}, f"{type(exc).__name__}: {exc}")
            phases.append(result)
            return result

        gateway = run("gateway", _gateway_phase, self.seed, clock)
        if gateway.passed:
            run("fleet_control", _fleet_control_phase, clock, gateway.metrics["draining_replicas"])
        else:
            phases.append(FleetE2EPhaseResult("fleet_control", False, {}, "Gateway drain evidence unavailable"))

        def upgrade():
            if self.work_dir is not None:
                self.work_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="fleet-e2e-", dir=self.work_dir) as directory:
                return _cross_upgrade_phase(Path(directory), self.seed, clock)

        run("cross_upgrade", upgrade)
        summary = {name: value for phase in phases for name, value in phase.metrics.items()}
        summary["phases_passed"] = sum(phase.passed for phase in phases)
        return FullFleetVerificationReportV3(
            all(phase.passed for phase in phases), tuple(phases),
            (time.perf_counter() - started) * 1000, summary,
        )


def format_fleet_e2e_markdown(report: FullFleetVerificationReportV3) -> str:
    """Render the verdict and the observations that support each phase."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Full-fleet control-plane verification", "",
        f"**{status}** · {report.elapsed_ms:.2f} ms", "",
        "| Phase | Result | Evidence |", "| --- | --- | --- |",
    ]
    for phase in report.phases:
        evidence = phase.detail or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        evidence = evidence.replace("|", r"\|").replace("\n", " ")
        name = phase.phase.replace("|", r"\|").replace("\n", " ")
        result = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {name} | {result} | {evidence} |")
    return "\n".join(lines) + "\n"
