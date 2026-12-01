# cython: annotation_typing=False
"""CPU-only verification for Waves 22–23 serving workflows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from operator import index
from threading import Barrier
from time import perf_counter
from typing import Any

from models.inkling2_small.serving.adaptive_kv_quant_precision_router import HybridKVPrecisionRouterV3
from models.inkling2_small.serving.quest_page_budget_calibrator import (
    AdaptiveQuestBudgetCalibratorV3,
    COMPILED_QUEST_PAGE_BUCKETS,
)
from models.inkling2_small.serving.request_idempotency_deduplicator import IdempotencySingleflightRegistryV3
from models.inkling2_small.serving.sse_anthropic_thinking_signature_codec import ThinkingBlockSignatureCodecV3
from models.inkling2_small.serving.utf8_byte_piece_and_surrogate_healer import (
    StreamingUTF8AndSurrogateHealerV3,
    sanitize_utf8_text_strict,
)


_CONTEXT_PAGES = 256
_PAGE_SIZE = 1024


@dataclass(frozen=True)
class Wave23PhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class Waves22To23VerificationReportV3:
    passed: bool
    phases: tuple[Wave23PhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _idempotency_singleflight_and_transient_retry(seed: int) -> dict[str, Any]:
    registry = IdempotencySingleflightRegistryV3(clock=lambda: 100.0)
    endpoint = "/v1/chat/completions"
    body = {"messages": [{"role": "user", "content": f"Check fixture {seed}"}]}
    tenant = "verification-tenant"

    def begin(key: str, *, stream: bool = False):
        return registry.begin(tenant, key, endpoint=endpoint, body=body, is_stream=stream)

    key = registry.extract_idempotency_key({"iDeMpOtEnCy-KeY": f" same-turn-{seed} "})
    _require(key is not None, "idempotency header was not recognized")
    gate = Barrier(4)

    def acquire(_: int):
        gate.wait(timeout=2.0)
        return begin(key)

    payload = b'{"id":"one-execution"}'
    with ThreadPoolExecutor(max_workers=4) as pool:
        acquired = tuple(pool.map(acquire, range(4)))
        leaders = [result for result in acquired if result.action == "leader_execute"]
        followers = [result for result in acquired if result.action == "follower_await"]
        _require(
            len(leaders) == 1 and len(followers) == 3
            and all(result.scoped_key_hash == leaders[0].scoped_key_hash for result in followers),
            "concurrent retries did not acquire one leader and three followers",
        )
        waiters = [
            pool.submit(registry.wait_for_leader, follower.scoped_key_hash, timeout_s=2.0)
            for follower in followers
        ]
        registry.complete_success(leaders[0].scoped_key_hash, status_code=200, response_bytes=payload)
        replies = tuple(waiter.result() for waiter in waiters)
    cached = begin(key)
    _require(
        all(reply is not None and reply.action == "replayed_cached"
            and reply.cached_status_code == 200 and reply.cached_response_bytes == payload
            and reply.cached_headers == {
                "Content-Type": "application/json", "X-Torad-Idempotency-Replayed": "true",
            } for reply in (*replies, cached)),
        "followers and later retries did not receive the exact successful replay",
    )
    mismatch = registry.begin(tenant, key, endpoint=endpoint, body={**body, "temperature": 0.9})
    _require(mismatch.action == "conflict_payload_mismatch", "a different payload reused the same key")

    failed = begin("transient")
    old_follower = begin("transient")
    _require(failed.action == "leader_execute" and old_follower.action == "follower_await",
             "transient fixture did not start with a coalesced execution")
    registry.complete_success(failed.scoped_key_hash, status_code=503, response_bytes=b"retry later")
    retry = begin("transient")
    _require(
        retry.action == "leader_execute" and retry.scoped_key_hash == failed.scoped_key_hash
        and registry.stats()["cached_entries"] == 1,
        "transient 503 remained cached instead of admitting a new generation",
    )
    failed_reply = registry.wait_for_leader(old_follower.scoped_key_hash, timeout_s=0.0)
    _require(
        failed_reply is not None and failed_reply.cached_status_code == 503
        and failed_reply.cached_response_bytes == b"retry later",
        "an old follower lost its result after the new generation started",
    )
    registry.complete_success(failed.scoped_key_hash, status_code=200, response_bytes=b"stale")
    registry.abort_inflight(failed.scoped_key_hash)
    stale_ignored = (
        registry.wait_for_leader(retry.scoped_key_hash, timeout_s=0.0) is None
        and registry.stats()["inflight_entries"] == 1
    )
    _require(stale_ignored, "a stale acquisition completed or aborted the current execution")
    registry.complete_success(retry.scoped_key_hash, status_code=200, response_bytes=b"fresh")
    _require(begin("transient").cached_response_bytes == b"fresh", "retry result was not cached")

    stream = begin("sse", stream=True)
    conflict = begin("sse", stream=True)
    _require(stream.action == "leader_execute" and conflict.action == "conflict_stream_in_flight",
             "an in-flight SSE response allowed unsafe replay or coalescing")
    registry.abort_inflight(stream.scoped_key_hash)
    return {
        "concurrent_leaders": len(leaders),
        "concurrent_followers": len(followers),
        "replay_status_code": cached.cached_status_code,
        "transient_status_code": failed_reply.cached_status_code,
        "retry_action": retry.action,
        "stale_completion_ignored": stale_ignored,
        "payload_conflict": mismatch.action,
        "stream_conflict": conflict.action,
    }


def _signed_thinking_and_utf8_surrogate_streaming(seed: int) -> dict[str, Any]:
    healer = StreamingUTF8AndSurrogateHealerV3()
    rocket = "🚀".encode("utf-8")
    byte_chunks = (
        healer.push_bytes(b"Probe " + rocket[:1]),
        healer.push_bytes(rocket[1:3]),
        healer.push_bytes(rocket[3:]),
    )
    high = healer.push_text(" and \ud83d")
    low = healer.push_text("\udca1.")
    final = healer.flush_final()
    chunks = (*byte_chunks, high, low, final)
    text = "".join(chunk.text for chunk in chunks)
    repaired = sum(chunk.repaired_surrogate_pairs for chunk in chunks)
    malformed = sum(chunk.replaced_malformed_units for chunk in chunks)
    _require(
        tuple(chunk.pending_utf8_bytes for chunk in byte_chunks) == (1, 3, 0)
        and high.pending_high_surrogate and not low.pending_high_surrogate
        and not final.pending_high_surrogate and not final.pending_utf8_bytes
        and repaired == 1 and malformed == 0 and text == "Probe 🚀 and 💡."
        and text == sanitize_utf8_text_strict("Probe 🚀 and 💡."),
        "split UTF-8 or UTF-16 did not produce the original scalar text",
    )

    # This reproducible key is only for the synthetic verification transcript.
    fixture_key = sha256(f"waves22-23 fixture {seed}".encode("ascii")).digest()
    codec = ThinkingBlockSignatureCodecV3(secret_key=fixture_key, key_id="fixture")
    model = "verification-model"
    block = codec.attach_signature_to_block({"type": "thinking", "thinking": text}, model_id=model)
    signature_event = codec.format_sse_signature_delta(0, block["signature"])
    wire = json.dumps((block, signature_event), ensure_ascii=False).encode("utf-8")
    decoded_block, event = json.loads(wire)
    _require(
        decoded_block == block and event == {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": block["signature"]},
        },
        "healed thinking or its signature_delta changed on the UTF-8 wire",
    )

    first_text = {"type": "text", "text": "First answer stays."}
    second_text = {"type": "text", "text": "Second answer stays."}
    injected = {**decoded_block, "thinking": text + " Tampered."}
    transcript = [
        {"role": "user", "content": "Check the first turn."},
        {"role": "assistant", "content": [decoded_block, first_text]},
        {"role": "user", "content": "Check the continuation."},
        {"role": "assistant", "content": [injected, second_text]},
    ]
    audited, summary = codec.audit_messages_thinking_blocks(
        transcript, model_id=model, drop_tampered_thinking=True,
    )
    _require(
        not summary.all_verified and summary.verified_blocks == summary.tampered_blocks == 1
        and not summary.unsigned_blocks and audited[:3] == transcript[:3]
        and audited[3]["content"] == [second_text] and transcript[3]["content"][0] == injected
        and codec.stats()["tampered_dropped"] == 1,
        "thinking audit did not preserve the signed first turn and strip only the tampered block",
    )
    return {
        "healed_text": text,
        "repaired_surrogate_pairs": repaired,
        "replaced_malformed_units": malformed,
        "signature_delta_type": event["delta"]["type"],
        "verified_blocks": summary.verified_blocks,
        "tampered_blocks_stripped": codec.stats()["tampered_dropped"],
    }


def _hysteresis_kv_precision_and_canary_circuit() -> dict[str, Any]:
    router = HybridKVPrecisionRouterV3()

    def select(free: float, **kwargs: Any):
        return router.select_precision(
            prompt_tokens=_CONTEXT_PAGES * _PAGE_SIZE, page_size=_PAGE_SIZE, free_hbm_ratio=free, **kwargs,
        )

    hbm_ratios = (0.60, 0.30, 0.42, 0.55)
    pressure = tuple(select(ratio) for ratio in hbm_ratios)
    modes = tuple(decision.kv_mode for decision in pressure)
    _require(
        modes == ("int8", "hybrid_int4", "hybrid_int4", "int8")
        and pressure[1].int8_near_window_pages == pressure[2].int8_near_window_pages == 10
        and pressure[1].int8_sink_pages == 2 and pressure[1].estimated_bytes_saved_ratio > 0,
        "KV precision did not latch under pressure or release above the exit threshold",
    )

    compaction = select(0.10, is_compaction=True, qos_tier="critical")
    protected = select(0.30, qos_tier="critical")
    emergency = select(0.10, qos_tier="critical")
    _require(
        compaction.kv_mode == "int8" and compaction.reason == "compaction_protected_int8"
        and protected.kv_mode == "int8" and emergency.kv_mode == "hybrid_int4"
        and emergency.reason == "emergency_hbm_pressure",
        "protected work did not distinguish compaction and critical emergency pressure",
    )

    canary_eligible = router.record_quality_canary(cosine_similarity=0.97, kl_divergence=0.04)
    blocked = select(0.10, qos_tier="critical")
    _require(not canary_eligible and blocked.kv_mode == "int8" and blocked.reason == "quality_canary_circuit_open",
             "a failing canary did not veto compression at emergency pressure")
    recovered = []
    eligible = []
    for _ in range(3):
        eligible.append(router.record_quality_canary(cosine_similarity=0.998, kl_divergence=0.005))
        recovered.append(select(0.30))
    recovery_modes = tuple(decision.kv_mode for decision in recovered)
    _require(
        tuple(eligible) == (False, False, True) and recovery_modes == ("int8", "int8", "hybrid_int4")
        and all(decision.reason == "quality_canary_circuit_open" for decision in recovered[:2])
        and not router.stats()["quality_circuit_open"],
        "quality circuit did not require three passing canaries before re-enabling hybrid",
    )
    return {
        "free_hbm_ratios": hbm_ratios,
        "hysteresis_modes": modes,
        "compaction_reason": compaction.reason,
        "critical_modes": (protected.kv_mode, emergency.kv_mode),
        "canary_block_reason": blocked.reason,
        "canary_eligibility_after_pass": tuple(eligible),
        "canary_recovery_modes": recovery_modes,
    }


def _quest_sparse_budget_recall_adaptation() -> dict[str, Any]:
    calibrator = AdaptiveQuestBudgetCalibratorV3()
    session = "verification-session"
    calibrator.observe_step_recall_proxy(session, topk_score_mass_coverage=0.96, output_entropy_nats=2.0)
    initial = calibrator.recommend_budget(session, total_committed_pages=_CONTEXT_PAGES)
    compaction = calibrator.recommend_budget(
        session, total_committed_pages=_CONTEXT_PAGES, is_compaction=True,
    )
    _require(
        initial.mode == "quest_sparse" and initial.effective_top_k_pages == 64
        and initial.pages_skipped == 192 and initial.hbm_bandwidth_savings_ratio == 0.75
        and compaction.mode == "full_attention" and compaction.effective_top_k_pages == _CONTEXT_PAGES
        and compaction.reason == "compaction_requires_full_attention",
        "healthy recall did not save 75% of page reads or compaction lost its dense override",
    )

    calibrator.observe_step_recall_proxy(session, topk_score_mass_coverage=0.35, output_entropy_nats=5.0)
    widened = calibrator.recommend_budget(session, total_committed_pages=_CONTEXT_PAGES)
    _require(
        widened.mode == "quest_sparse" and widened.effective_top_k_pages == 96
        and widened.effective_top_k_pages in COMPILED_QUEST_PAGE_BUCKETS
        and widened.hbm_bandwidth_savings_ratio < initial.hbm_bandwidth_savings_ratio,
        "falling score mass did not widen to the next compiled bucket",
    )

    for _ in range(4):
        calibrator.observe_step_recall_proxy(session, topk_score_mass_coverage=0.18, output_entropy_nats=7.0)
    diffuse = calibrator.recommend_budget(session, total_committed_pages=_CONTEXT_PAGES)
    _require(
        diffuse.mode == "full_attention" and diffuse.reason == "widened_to_full_attention"
        and diffuse.effective_top_k_pages == _CONTEXT_PAGES and diffuse.pages_skipped == 0,
        "sustained low coverage and high entropy did not restore full attention",
    )
    calibrator.close_session(session)
    fresh = calibrator.recommend_budget(session, total_committed_pages=_CONTEXT_PAGES)
    active = calibrator.stats()["active_sessions"]
    _require(active == 0 and fresh == initial, "session cleanup did not discard stale recall telemetry")
    return {
        "total_pages": _CONTEXT_PAGES,
        "initial_sparse_pages": initial.effective_top_k_pages,
        "initial_savings_ratio": initial.hbm_bandwidth_savings_ratio,
        "widened_sparse_pages": widened.effective_top_k_pages,
        "diffuse_reason": diffuse.reason,
        "compaction_reason": compaction.reason,
        "active_sessions_after_close": active,
    }


class Waves22To23RuntimeHarnessV3:
    """Run all four independent scenarios without a live server or accelerator."""

    def __init__(self, *, seed: int = 37) -> None:
        self._seed = index(seed)

    def run_all_phases(self) -> Waves22To23VerificationReportV3:
        start = perf_counter()
        scenarios = (
            ("idempotency_singleflight_and_transient_retry", _idempotency_singleflight_and_transient_retry, (self._seed,)),
            ("signed_thinking_and_utf8_surrogate_streaming", _signed_thinking_and_utf8_surrogate_streaming, (self._seed,)),
            ("hysteresis_kv_precision_and_canary_circuit", _hysteresis_kv_precision_and_canary_circuit, ()),
            ("quest_sparse_budget_recall_adaptation", _quest_sparse_budget_recall_adaptation, ()),
        )
        phases = []
        for phase, run, arguments in scenarios:
            try:
                phases.append(Wave23PhaseResult(phase, True, run(*arguments)))
            except Exception as exc:
                phases.append(Wave23PhaseResult(phase, False, {}, f"{type(exc).__name__}: {exc}"))
        passed = sum(result.passed for result in phases)
        return Waves22To23VerificationReportV3(
            passed == len(phases), tuple(phases), (perf_counter() - start) * 1000,
            {"seed": self._seed, "phases_total": len(phases), "phases_passed": passed,
             "phases_failed": len(phases) - passed},
        )


def format_waves_22_23_markdown(report: Waves22To23VerificationReportV3) -> str:
    """Render test evidence as Markdown without implying a live flight."""
    lines = [
        "# Waves 22–23 Verification", "",
        f"**{'PASS' if report.passed else 'FAIL'}** — "
        f"{sum(phase.passed for phase in report.phases)}/{len(report.phases)} phases, "
        f"{report.elapsed_ms:.2f} ms (CPU only; no network or TPU).", "",
    ]
    for result in report.phases:
        lines.extend((f"## {'PASS' if result.passed else 'FAIL'}: {result.phase}", ""))
        if result.detail:
            lines.extend((result.detail.replace("\n", " "), ""))
        for key, value in sorted(result.metrics.items()):
            lines.append(f"- {key}: {json.dumps(value, sort_keys=True, ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
