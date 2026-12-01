"""Regression tests for Track D protocol bridges, rate-limiter, idempotency, batches, and healers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import sqlite3
from threading import Barrier
import time

import pytest

from models.inkling2_small.serving.anthropic_message_batches_bridge import (
    AnthropicMessageBatchesAdapterV3,
)
from models.inkling2_small.serving.offline_batch_idle_filler import (
    OfflineBatchIdleSpoolerV3,
)
from models.inkling2_small.serving.openai_responses_stateful_bridge import (
    StatefulResponsesBridgeV3,
)
from models.inkling2_small.serving.request_idempotency_deduplicator import (
    IdempotencySingleflightRegistryV3,
)
from models.inkling2_small.serving.sse_responses_event_streamer import (
    ResponsesStreamAssemblerV3,
)
from models.inkling2_small.serving.streaming_stop_sequence_holdback import (
    StopHoldbackResult,
    StreamingStopSequenceHoldbackV3,
)
from models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket import (
    MultiDimensionalRateLimiterV3,
    TenantRateLimitQuotaV3,
)
from models.inkling2_small.serving.tool_call_schema_healer import (
    DeterministicToolCallHealerV3,
)
from models.inkling2_small.serving.utf8_byte_piece_and_surrogate_healer import (
    StreamingUTF8AndSurrogateHealerV3,
    UTF8StreamChunkResult,
)


def test_responses_bridge_tenant_scoping_and_public_response_redacts_full_messages():
    bridge = StatefulResponsesBridgeV3()
    t1 = bridge.resolve_request({"input": "secret tenant-a prompt"}, tenant_id="tenant-a")
    r1 = bridge.build_and_store_response(
        response_id="resp_t1",
        model="inkling-v3",
        resolved=t1,
        content="ok-a",
        committed_token_ids=(10, 11),
        tenant_id="tenant-a",
    )
    assert "full_messages" not in r1
    assert "messages" not in r1
    stored = bridge.get_stored("resp_t1", tenant_id="tenant-a")
    assert stored is not None and len(stored.full_messages) == 2

    # Same tenant can chain previous_response_id and reuse committed prefix tokens.
    t2 = bridge.resolve_request(
        {"previous_response_id": "resp_t1", "input": "next"},
        tenant_id="tenant-a",
    )
    assert t2.prior_token_ids == (10, 11)

    # Cross-tenant or unscoped lookup must raise KeyError / return None.
    with pytest.raises(KeyError):
        bridge.resolve_request({"previous_response_id": "resp_t1", "input": "steal"}, tenant_id="tenant-b")
    with pytest.raises(KeyError):
        bridge.resolve_request({"previous_response_id": "resp_t1", "input": "steal"})
    assert bridge.get_stored("resp_t1", tenant_id="tenant-b") is None
    assert bridge.get_stored("resp_t1") is None
    assert not bridge.delete_stored("resp_t1", tenant_id="tenant-b")
    assert bridge.get_stored("resp_t1", tenant_id="tenant-a") is not None

    with pytest.raises(ValueError, match="tenant_id"):
        bridge.build_and_store_response(model="m", resolved=t1, content="x", tenant_id="tenant-b")
    with pytest.raises(ValueError, match="tenant_id"):
        bridge.build_and_store_response(model="m", resolved=t1, content="x", tenant_id=None)

    # Unscoped resolved turn cannot be transferred to a named tenant at store time.
    t_unscoped = bridge.resolve_request({"input": "public prompt"})
    with pytest.raises(ValueError, match="tenant_id"):
        bridge.build_and_store_response(model="m", resolved=t_unscoped, content="x", tenant_id="tenant-a")
    r_unscoped = bridge.build_and_store_response(model="m", resolved=t_unscoped, content="x", tenant_id=None)
    assert bridge.get_stored(r_unscoped["id"]) is not None

    # Streaming assembler inherits tenant_id from resolved turn.
    t_stream = bridge.resolve_request({"input": "streamed"}, tenant_id="tenant-s")
    asm = ResponsesStreamAssemblerV3(response_id="resp_stream_s", model="inkling-v3", resolved=t_stream, bridge=bridge)
    frames = asm.open_stream() + asm.push_text_delta("hi") + asm.finalize(committed_token_ids=(5, 6))
    assert "full_messages" not in frames[-1].data["response"]
    assert bridge.get_stored("resp_stream_s", tenant_id="tenant-s") is not None
    with pytest.raises(KeyError):
        bridge.resolve_request({"previous_response_id": "resp_stream_s", "input": "x"}, tenant_id="tenant-a")


def test_idempotency_abort_is_idempotent_and_stale_inflight_expires():
    now = [0.0]
    reg = IdempotencySingleflightRegistryV3(inflight_timeout_s=10.0, clock=lambda: now[0])

    # Missing, empty, None aborts are safe no-ops.
    reg.abort_inflight("nonexistent")
    reg.abort_inflight("")
    reg.abort_inflight(None)

    # Completed key (cached) is untouched by abort_inflight.
    done = reg.begin("t1", "k-done", endpoint="/v1/chat/completions", body={"x": 1})
    reg.complete_success(done.scoped_key_hash, status_code=200, response_bytes=b'{"ok":true}')
    reg.abort_inflight(done.scoped_key_hash)
    reg.abort_inflight(str(done.scoped_key_hash))
    assert reg.begin("t1", "k-done", endpoint="/v1/chat/completions", body={"x": 1}).action == "replayed_cached"

    # Abandoned inflight entry expires after inflight_timeout_s and unblocks retry + waiters.
    leader = reg.begin("t1", "k-stale", endpoint="/v1/chat/completions", body={"x": 2})
    follower = reg.begin("t1", "k-stale", endpoint="/v1/chat/completions", body={"x": 2})
    assert leader.action == "leader_execute" and follower.action == "follower_await"
    now[0] = 10.0
    assert reg.wait_for_leader(follower.scoped_key_hash, timeout_s=1.0) is None
    retried = reg.begin("t1", "k-stale", endpoint="/v1/chat/completions", body={"x": 2})
    assert retried.action == "leader_execute"
    assert reg.stats()["inflight_expired"] == 1
    reg.abort_inflight(retried.scoped_key_hash)
    reg.abort_inflight(retried.scoped_key_hash)  # Idempotent second abort.
    assert reg.stats()["inflight_entries"] == 0


def test_idempotency_concurrent_waiters_wakeup_on_abort_and_completion():
    reg = IdempotencySingleflightRegistryV3()
    leader = reg.begin("t1", "k-abort-wake", endpoint="/v1/chat/completions", body={"x": 1})
    followers = [reg.begin("t1", "k-abort-wake", endpoint="/v1/chat/completions", body={"x": 1}) for _ in range(6)]
    barrier = Barrier(7)

    def await_follower(acq):
        barrier.wait(timeout=5)
        return reg.wait_for_leader(acq.scoped_key_hash, timeout_s=5.0)

    with ThreadPoolExecutor(max_workers=7) as pool:
        futs = [pool.submit(await_follower, f) for f in followers]
        barrier.wait(timeout=5)
        reg.abort_inflight(leader.scoped_key_hash)
        assert [f.result(timeout=5) for f in futs] == [None] * 6


def test_rate_limiter_zero_output_refund_guards_and_lru_bounds():
    now = [0.0]
    limiter = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=60, itpm=1000, otpm=100)},
        max_tenants=3,
        clock=lambda: now[0],
    )
    assert limiter._max_tenants == 3
    assert MultiDimensionalRateLimiterV3()._max_tenants == 4096

    # Reservation refunded in full when actual_output_tokens == 0 (error/cancel).
    dec = limiter.check_and_reserve("t1", uncached_input_tokens=10, reserved_output_tokens=80)
    assert dec.allowed and dec.remaining_output_tokens == 20
    assert limiter.reconcile_completion(dec.reservation_id, actual_output_tokens=0) is True
    assert limiter.reconcile_completion(dec.reservation_id, actual_output_tokens=0) is False
    assert limiter.reconcile_completion("", actual_output_tokens=0) is False
    assert limiter.reconcile_completion("missing", actual_output_tokens=0) is False
    with pytest.raises(ValueError):
        limiter.reconcile_completion(dec.reservation_id, actual_output_tokens=-1)
    with pytest.raises(ValueError):
        limiter.reconcile_completion(dec.reservation_id, actual_output_tokens=True)

    check = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=100)
    assert check.allowed and check.remaining_output_tokens == 0
    assert limiter.reconcile_completion(check.reservation_id, actual_output_tokens=0) is True

    # Bound per-tenant map growth via LRU eviction once refilled and idle.
    now[0] = 60.0
    assert limiter.check_and_reserve("t2", uncached_input_tokens=1, reserved_output_tokens=1).allowed
    assert limiter.check_and_reserve("t3", uncached_input_tokens=1, reserved_output_tokens=1).allowed
    now[0] = 120.0
    assert limiter.check_and_reserve("t4", uncached_input_tokens=1, reserved_output_tokens=1).allowed
    stats = limiter.stats()
    assert stats["tenant_count"] == 3 and stats["tenant_evictions"] == 1


def _batch_line(cid: str) -> str:
    return json.dumps({
        "custom_id": cid,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "m", "messages": [{"role": "user", "content": cid}]},
    })


def test_offline_batch_closed_guards_bounds_expiry_and_thread_safety(tmp_path):
    now = [100.0]
    spool = OfflineBatchIdleSpoolerV3(
        spool_dir=tmp_path,
        max_batch_items=3,
        max_jsonl_bytes=2048,
        max_retained_batches=2,
        batch_ttl_s=30.0,
        clock=lambda: now[0],
    )
    adapter = AnthropicMessageBatchesAdapterV3(spool, wall_clock=lambda: 1_700_000_000.0)

    # Bounds on items and bytes.
    with pytest.raises(ValueError, match="exceeds 3 items"):
        spool.submit_jsonl_batch("\n".join(_batch_line(str(i)) for i in range(4)))
    with pytest.raises(ValueError, match="exceeds 2048 bytes"):
        spool.submit_jsonl_batch(_batch_line("x" * 2100))

    # Expire transition via TTL and Anthropic adapter formatting/export.
    b1 = adapter.submit_message_batch({
        "requests": [
            {"custom_id": "done", "params": {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "1"}]}},
            {"custom_id": "exp", "params": {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "2"}]}},
        ]
    }, batch_id="msgbatch_exp")
    assert b1["expires_at"] != "9999-12-31T23:59:59Z"
    spool.record_item_result("msgbatch_exp", "done", response_body={
        "id": "msg_done", "model": "m",
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })
    now[0] = 130.0
    status = adapter.get_message_batch("msgbatch_exp")
    assert status["processing_status"] == "ended"
    assert status["request_counts"] == {"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 1}
    # Cancel on already-expired batch is idempotent and does not overwrite expired.
    assert adapter.cancel_message_batch("msgbatch_exp") == status
    # Late completion is ignored after expiry.
    assert spool.record_item_result("msgbatch_exp", "exp", error="late").status == "expired"
    rows = [json.loads(line) for line in adapter.export_message_batch_results_jsonl("msgbatch_exp").splitlines()]
    assert [(r["custom_id"], r["result"]["type"]) for r in rows] == [("done", "succeeded"), ("exp", "expired")]

    # Retention pruning evicts oldest terminal batch when max_retained_batches=2.
    spool.submit_jsonl_batch(_batch_line("a"), batch_id="active_1")
    spool.submit_jsonl_batch(_batch_line("b"), batch_id="active_2")
    assert spool.stats()["total_batches"] == 2
    with pytest.raises(ValueError, match="maximum retained active batches"):
        spool.submit_jsonl_batch(_batch_line("c"), batch_id="active_3")

    # Concurrent SQLite operations succeed without transaction/thread errors.
    spool_mt = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path / "mt", max_retained_batches=32)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: spool_mt.submit_jsonl_batch(_batch_line(f"t{i}"), batch_id=f"t{i}"), range(10)))
            list(pool.map(lambda i: spool_mt.cancel_batch(f"t{i}"), range(10)))
    finally:
        spool_mt.close()

    # Closed-DB guards raise RuntimeError cleanly across all methods.
    spool.close()
    spool.close()  # Idempotent close.
    assert isinstance(spool.stats(), dict)
    for fn in (
        lambda: spool.submit_jsonl_batch(_batch_line("after")),
        lambda: spool.pop_dispatchable_items(
            active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=1.0, free_slots=1, free_hbm_ratio=1.0,
        ),
        lambda: spool.record_item_result("active_1", "a", error="late"),
        lambda: spool.cancel_batch("active_1"),
        lambda: spool.expire_batch("active_1"),
        lambda: spool.expire_stale_batches(1.0),
        lambda: spool.export_results_jsonl("active_1"),
        lambda: adapter.get_message_batch("active_1"),
        lambda: adapter.cancel_message_batch("active_1"),
        lambda: adapter.export_message_batch_results_jsonl("active_1"),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            fn()


def test_stop_holdback_utf8_and_tool_call_healer_edge_cases():
    # Overlapping stops + idempotent flush_final.
    hb = StreamingStopSequenceHoldbackV3(["aba", "babac"])
    assert hb.push("xab") == StopHoldbackResult("x", False, None, 2)
    assert hb.push("abac") == StopHoldbackResult("", True, "aba", 0)
    assert hb.flush_final() == StopHoldbackResult("", True, "aba", 0)
    assert hb.flush_final() == StopHoldbackResult("", True, "aba", 0)

    hb_eof = StreamingStopSequenceHoldbackV3(["</stop>"])
    assert hb_eof.push("hello</st") == StopHoldbackResult("hello", False, None, 4)
    assert hb_eof.flush_final() == StopHoldbackResult("</st", False, None, 0)
    assert hb_eof.flush_final() == StopHoldbackResult("", False, None, 0)

    # UTF-8 split + lone surrogate + idempotent flush_final.
    healer = StreamingUTF8AndSurrogateHealerV3()
    assert healer.push_text("hi\ud83d") == UTF8StreamChunkResult("hi", 0, True, 0, 0)
    assert healer.push_bytes(b"\xf0\x9f") == UTF8StreamChunkResult("", 2, True, 0, 0)
    assert healer.push_bytes(b"\x98\x80") == UTF8StreamChunkResult("\ufffd😀", 0, False, 0, 1)
    assert healer.push_text("\ud800") == UTF8StreamChunkResult("", 0, True, 0, 0)
    assert healer.flush_final() == UTF8StreamChunkResult("\ufffd", 0, False, 0, 1)
    assert healer.flush_final() == UTF8StreamChunkResult("", 0, False, 0, 0)

    # Tool call healer edge cases: nested trailing commas + invalid call + non-finite Decimal enum.
    tc_healer = DeterministicToolCallHealerV3()
    tools = tc_healer.compile_tools([
        {"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "bad_enum", "parameters": {"enum": [Decimal("NaN")]}}},
    ])
    assert tools["bad_enum"]["schema_error"] == "invalid_tool_schema"
    repaired, audit = tc_healer.validate_and_heal_call(
        {"id": "c1", "function": {"name": "edit", "arguments": '{"arr":[1,2,],"obj":{"k":"a\nb",},}'}},
        tools,
    )
    assert audit.status == "repaired_syntactic"
    assert json.loads(repaired["function"]["arguments"]) == {"arr": [1, 2], "obj": {"k": "a\nb"}}
    sentinel, bad_call_audit = tc_healer.validate_and_heal_call("not-a-mapping", tools)  # type: ignore[arg-type]
    assert bad_call_audit.status == "invalid_json" and bad_call_audit.error_code == "invalid_call"
    assert sentinel == {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
    batch_calls, batch_audits = tc_healer.validate_and_heal_batch(
        ["not-a-mapping", {"id": "c2", "function": {"name": "edit", "arguments": "{}"}}],  # type: ignore[list-item]
        [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}],
    )
    assert batch_calls[0] == {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
    assert [a.status for a in batch_audits] == ["invalid_json", "valid"]


def test_idempotency_bare_digest_follower_expired_leader_and_wait_cap():
    now = [0.0]
    reg = IdempotencySingleflightRegistryV3(inflight_timeout_s=10.0, clock=lambda: now[0])
    leader1 = reg.begin("t1", "k-gen", endpoint="/v1/chat/completions", body={"a": 1})
    follower1 = reg.begin("t1", "k-gen", endpoint="/v1/chat/completions", body={"a": 1})
    bare_digest = str(leader1.scoped_key_hash)

    # Neither bare digest nor follower handle can abort or complete an active leader.
    reg.abort_inflight(bare_digest)
    reg.abort_inflight(follower1.scoped_key_hash)
    reg.complete_success(bare_digest, status_code=200, response_bytes=b"forged")
    reg.complete_success(follower1.scoped_key_hash, status_code=200, response_bytes=b"forged")
    assert reg.stats()["inflight_entries"] == 1
    assert reg.stats()["cached_entries"] == 0

    # Expired leader cannot cache after deadline even before any retry arrives.
    now[0] = 10.0
    reg.complete_success(leader1.scoped_key_hash, status_code=200, response_bytes=b"too-late")
    assert reg.stats()["cached_entries"] == 0
    assert reg.stats()["inflight_expired"] == 1

    # Replacement generation cannot be clobbered by stale handle or bare digest.
    leader2 = reg.begin("t1", "k-gen", endpoint="/v1/chat/completions", body={"a": 1})
    assert leader2.action == "leader_execute"
    reg.abort_inflight(leader1.scoped_key_hash)
    reg.abort_inflight(bare_digest)
    reg.complete_success(leader1.scoped_key_hash, status_code=200, response_bytes=b"stale")
    reg.complete_success(bare_digest, status_code=200, response_bytes=b"stale")
    assert reg.stats()["inflight_entries"] == 1
    reg.complete_success(leader2.scoped_key_hash, status_code=200, response_bytes=b"fresh-gen2")
    assert reg.begin("t1", "k-gen", endpoint="/v1/chat/completions", body={"a": 1}).cached_response_bytes == b"fresh-gen2"
    # Bare string copy of an expired follower handle cannot read a replacement's cached result.
    assert reg.wait_for_leader(bare_digest, timeout_s=0.0) is None
    assert reg.wait_for_leader(follower1.scoped_key_hash, timeout_s=0.0) is None

    # wait_for_leader caps wait duration at acquired lease remaining life.
    live_reg = IdempotencySingleflightRegistryV3(inflight_timeout_s=0.05)
    live_leader = live_reg.begin("t1", "k-cap", endpoint="/v1/chat/completions", body={"b": 2})
    live_follower = live_reg.begin("t1", "k-cap", endpoint="/v1/chat/completions", body={"b": 2})
    assert live_leader.action == "leader_execute" and live_follower.action == "follower_await"
    t0 = time.monotonic()
    assert live_reg.wait_for_leader(live_follower.scoped_key_hash, timeout_s=30.0) is None
    assert time.monotonic() - t0 < 1.0
    assert live_reg.stats()["inflight_entries"] == 0


def test_rate_limiter_delayed_refund_cannot_admit_double_burst():
    now = [0.0]
    limiter = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=600, itpm=10_000, otpm=60)},
        clock=lambda: now[0],
    )
    # Request A reserves full output burst (60) at t=0.
    req_a = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert req_a.allowed and req_a.remaining_output_tokens == 0

    # At t=60, bucket refills to 60; Request B spends full burst (60).
    now[0] = 60.0
    req_b = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert req_b.allowed and req_b.remaining_output_tokens == 0

    # Delayed cancellation of A (actual=0) MUST NOT restore B's spent tokens.
    assert limiter.reconcile_completion(req_a.reservation_id, actual_output_tokens=0) is True
    req_c = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=1)
    assert not req_c.allowed and req_c.limiting_dimension == "output_tokens"

    # Partial refill case: t=120 refills to 60; D reserves 60, t=140 refills 20, E reserves 20,
    # D cancels with 0 -> refunds only the 40 unrefilled tokens (exact balance = 40).
    assert limiter.reconcile_completion(req_b.reservation_id, actual_output_tokens=60) is True
    now[0] = 120.0
    req_d = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert req_d.allowed
    now[0] = 140.0
    req_e = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=20)
    assert req_e.allowed and req_e.remaining_output_tokens == 0
    assert limiter.reconcile_completion(req_d.reservation_id, actual_output_tokens=0) is True
    obs = limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=40)
    assert obs.allowed and obs.remaining_output_tokens == 0
    assert not limiter.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=1).allowed


def test_rate_limiter_order_independence_and_huge_integer_overage():
    def run_order(first_zero: bool, *, with_c: bool, refill_s: float) -> int:
        now = [0.0]
        lim = MultiDimensionalRateLimiterV3(
            default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=600, itpm=10_000, otpm=60)},
            clock=lambda: now[0],
        )
        a = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=30)
        b = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=30)
        assert a.allowed and b.allowed
        now[0] = refill_s
        if with_c:
            c = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=30)
            assert c.allowed
        if first_zero:
            assert lim.reconcile_completion(a.reservation_id, actual_output_tokens=0) is True
            assert lim.reconcile_completion(b.reservation_id, actual_output_tokens=30) is True
        else:
            assert lim.reconcile_completion(b.reservation_id, actual_output_tokens=30) is True
            assert lim.reconcile_completion(a.reservation_id, actual_output_tokens=0) is True
        probe = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=0)
        assert probe.allowed
        return probe.remaining_output_tokens

    # Both reconciliation orders (A=0, B=30 vs B=30, A=0) yield identical remaining output tokens.
    assert run_order(True, with_c=False, refill_s=0.0) == run_order(False, with_c=False, refill_s=0.0) == 30
    assert run_order(True, with_c=False, refill_s=10.0) == run_order(False, with_c=False, refill_s=10.0) == 30
    assert run_order(True, with_c=False, refill_s=30.0) == run_order(False, with_c=False, refill_s=30.0) == 30
    assert run_order(True, with_c=True, refill_s=30.0) == run_order(False, with_c=True, refill_s=30.0) == 0

    # Absurdly huge integer overage clamps cleanly without float OverflowError.
    lim = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=60, itpm=1000, otpm=60)},
        clock=lambda: 0.0,
    )
    req = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=10)
    assert req.allowed
    assert lim.reconcile_completion(req.reservation_id, actual_output_tokens=10**400) is True
    denied = lim.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=1)
    assert not denied.allowed and denied.limiting_dimension == "output_tokens" and denied.retry_after_s == 61.0

    # Expired reservation from t=0 aged out by t=120 must NOT zero spent_output or suppress t=119 refund.
    t = [0.0]
    lim_exp = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=600, itpm=10_000, otpm=60)},
        reservation_ttl_s=120.0,
        clock=lambda: t[0],
    )
    old_a = lim_exp.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert old_a.allowed
    t[0] = 119.0
    fresh_b = lim_exp.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert fresh_b.allowed and fresh_b.remaining_output_tokens == 0
    t[0] = 120.0  # old_a expires here after 120s (>= 60 tokens aged out)
    assert lim_exp.reconcile_completion(fresh_b.reservation_id, actual_output_tokens=0) is True
    probe = lim_exp.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert probe.allowed and probe.remaining_output_tokens == 0

    # Live quota rate drop (60 tok/min for t=0..119, then 1 tok/min at t=119) preserves
    # accrued refill from t=0..119 when old_a expires at t=120.
    t2 = [0.0]
    lim_drop = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": TenantRateLimitQuotaV3(rpm=600, itpm=10_000, otpm=60)},
        reservation_ttl_s=120.0,
        clock=lambda: t2[0],
    )
    old_drop = lim_drop.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=60)
    assert old_drop.allowed
    t2[0] = 119.0
    lim_drop.set_tenant_quota("t1", TenantRateLimitQuotaV3(rpm=600, itpm=10_000, otpm=1))
    fresh_drop = lim_drop.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=1)
    assert fresh_drop.allowed and fresh_drop.remaining_output_tokens == 0
    t2[0] = 120.0  # old_drop expires after accruing 119 tok/min*min during t=0..119
    assert lim_drop.reconcile_completion(fresh_drop.reservation_id, actual_output_tokens=0) is True
    probe_drop = lim_drop.check_and_reserve("t1", uncached_input_tokens=0, reserved_output_tokens=1)
    assert probe_drop.allowed and probe_drop.remaining_output_tokens == 0


def test_batch_retired_ids_dispatch_generations_wall_clock_and_atomic_export(tmp_path):
    # 1. Retired/pruned batch_id cannot be reused; dispatch_generation rejects stale callbacks.
    wall = [1_700_000_000.0]
    spool = OfflineBatchIdleSpoolerV3(
        spool_dir=tmp_path / "gen",
        max_retained_batches=2,
        batch_ttl_s=60.0,
        wall_clock=lambda: wall[0],
    )
    try:
        s1 = spool.submit_jsonl_batch(_batch_line("item1"), batch_id="reused-id")
        assert s1.created_at == 1_700_000_000.0
        ((bid, spec1),) = spool.pop_dispatchable_items(
            active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=1.0, free_slots=1, free_hbm_ratio=1.0,
        )
        assert bid == "reused-id" and spec1.dispatch_generation == 1
        spool.cancel_batch("reused-id")
        # Force pruning of "reused-id" by adding 2 newer batches.
        spool.submit_jsonl_batch(_batch_line("a"), batch_id="keep-1")
        spool.submit_jsonl_batch(_batch_line("b"), batch_id="keep-2")
        with pytest.raises(ValueError, match="already exists"):
            spool.submit_jsonl_batch(_batch_line("item1"), batch_id="reused-id")
        # Late worker callback for pruned batch returns None cleanly (no KeyError crash).
        assert spool.record_dispatched_item_result(
            "reused-id", "item1", dispatch_generation=spec1.dispatch_generation, response_body={"late": True},
        ) is None
    finally:
        spool.close()

    # 2. Reopen simulates restart with different monotonic clock; durable wall_clock expires keep-1/keep-2
    #    and durable monotonic dispatch_generation never resets across prunes or restarts.
    reopened = OfflineBatchIdleSpoolerV3(
        spool_dir=tmp_path / "gen",
        max_retained_batches=4,
        batch_ttl_s=60.0,
        clock=lambda: 1.0,  # tiny monotonic uptime after host reboot
        wall_clock=lambda: wall[0],
    )
    try:
        ((b_k1, spec_k1),) = reopened.pop_dispatchable_items(
            active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=1.0, free_slots=1, free_hbm_ratio=1.0,
        )
        assert b_k1 == "keep-1" and spec_k1.dispatch_generation == 2
    finally:
        reopened.close()

    reopened2 = OfflineBatchIdleSpoolerV3(
        spool_dir=tmp_path / "gen",
        max_retained_batches=4,
        batch_ttl_s=10.0,  # different TTL on reopened spooler must NOT override saved expires_at
        clock=lambda: 0.5,
        wall_clock=lambda: wall[0],
    )
    try:
        # At t+20, keep-1/keep-2 still have persisted expires_at = t+60 (not prematurely expired by batch_ttl_s=10).
        wall[0] = 1_700_000_020.0
        assert reopened2.expire_stale_batches() == ()
        ((b_k1_again, spec_k1_gen3),) = reopened2.pop_dispatchable_items(
            active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=1.0, free_slots=1, free_hbm_ratio=1.0,
        )
        assert b_k1_again == "keep-1" and spec_k1_gen3.dispatch_generation == 3
        # Stale gen-2 callback is ignored; strict record_dispatched_item_result with gen-3 succeeds.
        stale_res = reopened2.record_dispatched_item_result(
            "keep-1", "a", dispatch_generation=2, response_body={"from": "stale"},
        )
        assert stale_res.status == "in_progress" and stale_res.completed_requests == 0
        good_res = reopened2.record_dispatched_item_result(
            "keep-1", "a", dispatch_generation=3, response_body={"from": "gen3"},
        )
        assert good_res.status == "completed" and good_res.completed_requests == 1
        assert good_res.expires_at == 1_700_000_060.0

        # Advance wall clock past persisted expires_at -> keep-2 expires even with tiny monotonic clock.
        wall[0] = 1_700_000_060.0
        assert reopened2.stats()["batches_by_status"]["expired"] == 1
    finally:
        reopened2.close()

    # 2b. Anthropic adapter reads persisted expires_at even when reopened without batch_ttl_s.
    persisted_dir = tmp_path / "persisted_exp"
    s_orig = OfflineBatchIdleSpoolerV3(spool_dir=persisted_dir, batch_ttl_s=45.0, wall_clock=lambda: 1_700_000_000.0)
    a_orig = AnthropicMessageBatchesAdapterV3(s_orig, wall_clock=lambda: 1_700_000_000.0)
    try:
        created = a_orig.submit_message_batch({
            "requests": [{"custom_id": "x1", "params": {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}}]
        }, batch_id="msgbatch_persisted")
        assert created["expires_at"] == "2023-11-14T22:14:05Z"
    finally:
        s_orig.close()
    s_re = OfflineBatchIdleSpoolerV3(spool_dir=persisted_dir, batch_ttl_s=None, wall_clock=lambda: 1_700_000_010.0)
    a_re = AnthropicMessageBatchesAdapterV3(s_re, wall_clock=lambda: 1_700_000_010.0)
    try:
        assert a_re.get_message_batch("msgbatch_persisted")["expires_at"] == "2023-11-14T22:14:05Z"
    finally:
        s_re.close()

    # 2c. Legacy pre-migration SQLite DB (no expires_at/dispatch_generation/spool_meta, small monotonic created_at)
    #     rebases active rows cleanly into wall-clock domain and does not immediately expire them.
    legacy_dir = tmp_path / "legacy_db"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_db = legacy_dir / "offline-batches.sqlite3"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript("""
            CREATE TABLE jobs (
                batch_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                total_requests INTEGER NOT NULL,
                completed_requests INTEGER NOT NULL DEFAULT 0,
                failed_requests INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                completed_at REAL
            );
            CREATE TABLE items (
                id INTEGER PRIMARY KEY,
                batch_id TEXT NOT NULL REFERENCES jobs(batch_id),
                custom_id TEXT NOT NULL,
                body TEXT NOT NULL,
                prefix_group_key TEXT NOT NULL,
                estimated_prompt_tokens INTEGER NOT NULL,
                state TEXT NOT NULL,
                response_body TEXT,
                error TEXT,
                UNIQUE (batch_id, custom_id)
            );
        """)
        conn.execute(
            "INSERT INTO jobs (batch_id, status, total_requests, created_at) VALUES ('legacy_job', 'in_progress', 1, 1234.5)"
        )
        conn.execute(
            """INSERT INTO items (batch_id, custom_id, body, prefix_group_key, estimated_prompt_tokens, state)
               VALUES ('legacy_job', 'c1', '{"model":"m","messages":[{"role":"user","content":"hi"}],"_torad_message_batch_created_at":1700000000.0}', '0000000000000000', 4, 'queued')"""
        )
        conn.commit()
    finally:
        conn.close()

    mig_wall = [1_700_005_000.0]
    migrated = OfflineBatchIdleSpoolerV3(
        spool_dir=legacy_dir, batch_ttl_s=60.0, wall_clock=lambda: mig_wall[0],
    )
    mig_adapter = AnthropicMessageBatchesAdapterV3(migrated, wall_clock=lambda: mig_wall[0])
    try:
        assert migrated.expire_stale_batches(max_age_s=60.0) == ()
        st = migrated.stats()
        assert st["batches_by_status"]["in_progress"] == 1 and st["batches_by_status"]["expired"] == 0
        # Rebased Anthropic batch formats absolute epoch expires_at (1_700_005_060Z), not marker+60s.
        mig_status = mig_adapter.get_message_batch("legacy_job")
        assert mig_status["created_at"] == "2023-11-14T22:13:20Z"
        assert mig_status["expires_at"] == "2023-11-14T23:37:40Z"
        ((l_bid, l_spec),) = migrated.pop_dispatchable_items(
            active_interactive_count=0, pending_interactive_count=0,
            last_interactive_completed_age_s=1.0, free_slots=1, free_hbm_ratio=1.0,
        )
        assert l_bid == "legacy_job" and l_spec.dispatch_generation >= 1
        # Expiry at 1_700_005_060Z also formats ended_at from absolute epoch timestamp.
        mig_wall[0] = 1_700_005_060.0
        ended_mig = mig_adapter.get_message_batch("legacy_job")
        assert ended_mig["processing_status"] == "ended"
        assert ended_mig["ended_at"] == "2023-11-14T23:37:40Z"
    finally:
        migrated.close()

    # 3. Default wall_clock uses epoch time.time(), not monotonic.
    default_spool = OfflineBatchIdleSpoolerV3(spool_dir=tmp_path / "epoch")
    try:
        summary = default_spool.submit_jsonl_batch(_batch_line("e1"), batch_id="epoch-batch")
        assert summary.created_at > 1_700_000_000.0
    finally:
        default_spool.close()

    # 4. Atomic export snapshot in AnthropicMessageBatchesAdapterV3 does not split sweep across TTL boundary.
    ticks = iter([1_700_000_000.0, 1_700_000_009.0, 1_700_000_011.0, 1_700_000_012.0])
    last_t = [1_700_000_000.0]

    def stepping_wall():
        try:
            last_t[0] = next(ticks)
        except StopIteration:
            pass
        return last_t[0]

    spool_atomic = OfflineBatchIdleSpoolerV3(batch_ttl_s=10.0, wall_clock=stepping_wall)
    adapter_atomic = AnthropicMessageBatchesAdapterV3(spool_atomic, wall_clock=lambda: 1_700_000_000.0)
    try:
        adapter_atomic.submit_message_batch({
            "requests": [
                {"custom_id": "u1", "params": {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}},
            ]
        }, batch_id="msgbatch_step")
        # First export tick is t+9 (not expired) -> single sweep sees in_progress, returns "" cleanly.
        assert adapter_atomic.export_message_batch_results_jsonl("msgbatch_step") == ""
        # Next export tick is t+11 (expired) -> single sweep transitions and exports expired row atomically.
        exported = [json.loads(line) for line in adapter_atomic.export_message_batch_results_jsonl("msgbatch_step").splitlines()]
        assert exported == [{"custom_id": "u1", "result": {"type": "expired"}}]
    finally:
        spool_atomic.close()

    # 5. Failed write rolls back cleanly (in_transaction is False) so next write succeeds.
    tx_spool = OfflineBatchIdleSpoolerV3()
    try:
        with pytest.raises(sqlite3.OperationalError):
            with tx_spool._lock, tx_spool._write():
                tx_spool._db.execute("SELECT * FROM nonexistent_table")
        assert not tx_spool._db.in_transaction
        assert tx_spool.submit_jsonl_batch(_batch_line("after-err"), batch_id="after-err").status == "in_progress"
    finally:
        tx_spool.close()
