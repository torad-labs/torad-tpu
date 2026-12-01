"""Exercise tenant isolation, replay policy, and generation-safe singleflight."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
from threading import Barrier

import pytest

from models.inkling2_small.serving import request_idempotency_deduplicator as idem


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def start(registry, key="retry-key", *, tenant="tenant-a", body=None, stream=False):
    return registry.begin(
        tenant, key, endpoint="/v1/chat/completions",
        body={"messages": [{"role": "user", "content": "one"}]} if body is None else body,
        is_stream=stream,
    )


def complete(registry, acquisition, payload=b"response", code=200):
    registry.complete_success(acquisition.scoped_key_hash, status_code=code, response_bytes=payload)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"Idempotency-Key": "  ", "X-Idempotency-Key": " fallback "}, "fallback"),
        ({"x-iDeMpOtEnCy-kEy": " retry-me "}, "retry-me"),
        ({"x-idempotency-key": "other", "IDEMPOTENCY-KEY": " preferred "}, "preferred"),
        ({"idempotency-key": " "}, None),
        ({"idempotency-key": "k" * 256}, "k" * 256),
    ],
)
def test_extract_key_prefers_standard_header_case_insensitively(headers, expected):
    assert idem.IdempotencySingleflightRegistryV3.extract_idempotency_key(headers) == expected


@pytest.mark.parametrize("bad", ["q" * 257, "bad\n", "\rkey", "bad\tkey", "\x00key", "bad\x7fkey", "bad\x85key"])
def test_invalid_keys_are_rejected_in_extraction_and_direct_admission(bad):
    registry = idem.IdempotencySingleflightRegistryV3()
    with pytest.raises(ValueError):
        registry.extract_idempotency_key({"Idempotency-Key": bad})
    with pytest.raises(ValueError):
        start(registry, key=bad)
    assert registry.stats()["leaders_started"] == 0


def test_scope_and_fingerprint_use_canonical_json_without_raw_identifiers():
    registry = idem.IdempotencySingleflightRegistryV3()
    tenant, key = "tenant-sensitive", "idempotency-sensitive"
    body = {"outer": {"b": 2, "a": "prompt-sensitive"}, "token": [1, 2]}
    reorder = {"token": [1, 2], "outer": {"a": "prompt-sensitive", "b": 2}}
    baseline = registry.compute_request_fingerprint("/one", body)
    assert len(baseline) == 32 and baseline == registry.compute_request_fingerprint("/one", reorder)
    assert baseline != registry.compute_request_fingerprint("/two", body)
    assert baseline != registry.compute_request_fingerprint("/one", {**body, "token": [2, 1]})

    first = start(registry, key=key, tenant=tenant, body=body)
    assert first.action == "leader_execute"
    assert re.fullmatch(r"[0-9a-f]+", first.scoped_key_hash)
    assert all(secret not in json.dumps(asdict(first)) for secret in (tenant, key, "prompt-sensitive"))
    assert start(registry, key=key, tenant=tenant, body=reorder).action == "follower_await"

    other = start(registry, key=key, tenant="another", body=reorder)
    assert other.action == "leader_execute" and other.scoped_key_hash != first.scoped_key_hash
    bypass = start(registry, key=None)
    assert bypass.action == "bypass_no_key" and not bypass.scoped_key_hash


def test_payload_conflicts_are_detected_before_stream_or_replay_dispatch():
    registry = idem.IdempotencySingleflightRegistryV3()
    leader = start(registry, stream=True)
    assert start(registry).action == "conflict_stream_in_flight"
    assert start(registry, body={"different": True}, stream=True).action == "conflict_payload_mismatch"
    assert registry.begin("tenant-a", "retry-key", endpoint="/other", body={}).action == "conflict_payload_mismatch"

    registry.complete_success(
        leader.scoped_key_hash, status_code=201, response_bytes=b"event: response.completed\n\n",
        content_type="text/event-stream",
    )
    assert start(registry, body={"different": True}).action == "conflict_payload_mismatch"
    replayed = start(registry, stream=True)
    assert replayed.action == "replayed_cached" and replayed.cached_status_code == 201
    assert replayed.cached_response_bytes == b"event: response.completed\n\n"
    assert replayed.cached_headers == {
        "Content-Type": "text/event-stream", "X-Torad-Idempotency-Replayed": "true",
    }
    replayed.cached_headers["Content-Type"] = "changed"
    assert start(registry, stream=True).cached_headers["Content-Type"] == "text/event-stream"
    stats = registry.stats()
    assert (stats["payload_conflicts"], stats["stream_conflicts"], stats["replayed_hits"]) == (3, 1, 2)


def test_nonstream_leader_never_coalesces_a_streaming_follower():
    registry = idem.IdempotencySingleflightRegistryV3()
    assert start(registry).action == "leader_execute"
    assert start(registry, stream=True).action == "conflict_stream_in_flight"


def test_parallel_callers_share_one_leader_and_get_identical_payload():
    registry = idem.IdempotencySingleflightRegistryV3()
    parties = Barrier(12)

    def call():
        acquired = start(registry)
        parties.wait(timeout=5)
        if acquired.action == "leader_execute":
            complete(registry, acquired, b"one TPU execution")
            return acquired.action, b"one TPU execution"
        assert acquired.action == "follower_await"
        replay = registry.wait_for_leader(acquired.scoped_key_hash, timeout_s=5)
        assert replay is not None and replay.action == "replayed_cached"
        assert replay.cached_status_code == 200
        return acquired.action, replay.cached_response_bytes

    with ThreadPoolExecutor(max_workers=12) as workers:
        outcomes = list(workers.map(lambda _: call(), range(12)))
    assert sum(action == "leader_execute" for action, _ in outcomes) == 1
    assert {payload for _, payload in outcomes} == {b"one TPU execution"}
    assert registry.stats()["followers_coalesced"] == 11


@pytest.mark.parametrize(("code", "payload"), [(429, b"retry"), (503, b"retry"), (200, b"oversized")])
def test_uncacheable_results_reach_joined_followers_even_after_next_leader_starts(code, payload):
    registry = idem.IdempotencySingleflightRegistryV3(max_total_bytes=5)
    leader = start(registry)
    follower = start(registry)
    complete(registry, leader, payload, code)
    assert registry.stats()["cached_entries"] == 0

    retry = start(registry)
    assert retry.action == "leader_execute" and retry.scoped_key_hash == leader.scoped_key_hash
    replay = registry.wait_for_leader(follower.scoped_key_hash, timeout_s=0)
    assert replay.cached_status_code == code and replay.cached_response_bytes == payload
    assert registry.wait_for_leader(retry.scoped_key_hash, timeout_s=0) is None


def test_timeout_does_not_cancel_leader_abort_releases_scope_and_stale_leader_is_ignored():
    registry = idem.IdempotencySingleflightRegistryV3()
    leader, follower = start(registry), start(registry)
    assert registry.wait_for_leader(follower.scoped_key_hash, timeout_s=0) is None
    assert registry.stats()["inflight_entries"] == 1
    registry.abort_inflight(leader.scoped_key_hash, error_message="sensitive reason")
    retry = start(registry)
    assert retry.action == "leader_execute"
    assert registry.wait_for_leader(follower.scoped_key_hash, timeout_s=0) is None
    complete(registry, leader, b"stale")
    registry.abort_inflight(leader.scoped_key_hash)
    assert registry.stats()["inflight_entries"] == 1
    complete(registry, retry, b"fresh")
    assert start(registry).cached_response_bytes == b"fresh"


def test_replay_lru_byte_and_entry_limits_and_expiry(clock=None):
    clock = Clock()
    registry = idem.IdempotencySingleflightRegistryV3(max_entries=2, max_total_bytes=6, ttl_seconds=10, clock=clock)
    for key in ("a", "b"):
        complete(registry, start(registry, key), b"123")
    assert start(registry, "a").action == "replayed_cached"
    complete(registry, start(registry, "c"), b"ABC")
    assert start(registry, "b").action == "leader_execute"
    assert registry.stats()["evictions"] == 1
    clock.now = 9
    assert start(registry, "a").action == "replayed_cached"
    clock.now = 10
    assert start(registry, "a").action == "leader_execute"
    stats = registry.stats()
    assert stats["cached_entries"] == stats["cached_bytes"] == 0


def test_oversized_admission_does_not_evict_completed_responses_or_inflight_work():
    registry = idem.IdempotencySingleflightRegistryV3(max_entries=1, max_total_bytes=2)
    first = start(registry, "first")
    follower = start(registry, "first")
    complete(registry, first, b"a")
    pending = start(registry, "pending")
    complete(registry, start(registry, "oversized"), b"too big")
    assert start(registry, "first").action == "replayed_cached"
    assert start(registry, "pending").action == "follower_await"
    complete(registry, pending, b"bb")
    assert registry.wait_for_leader(follower.scoped_key_hash, timeout_s=0).cached_response_bytes == b"a"
    assert registry.stats()["cached_bytes"] == 2


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(idem.__file__).name
    shutil.copyfile(idem.__file__, source)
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


def test_stale_leader_reaping_unblocks_scope_and_cannot_replace_new_result():
    clock = Clock()
    registry = idem.IdempotencySingleflightRegistryV3(clock=clock, inflight_ttl_s=2)
    old = start(registry)
    waiter = start(registry)
    clock.now = 2
    fresh = start(registry)
    assert fresh.action == "leader_execute"
    complete(registry, old, b"stale")
    assert registry.wait_for_leader(waiter.scoped_key_hash, timeout_s=0) is None
    assert registry.stats()["inflight_entries"] == 1
    complete(registry, fresh, b"fresh")
    assert start(registry).cached_response_bytes == b"fresh"
    start(registry, key="never-completed")
    clock.now = 4
    assert registry.stats()["inflight_entries"] == 0
    with pytest.raises(ValueError, match="tenant_id"):
        start(registry, tenant=" ")


def test_async_wait_wakes_on_worker_completion_without_using_worker_for_wait():
    import asyncio

    async def run():
        registry = idem.IdempotencySingleflightRegistryV3()
        leader = start(registry)
        follower = start(registry)
        waits = [asyncio.create_task(registry.wait_for_leader_async(follower.scoped_key_hash))
                 for _ in range(40)]
        await asyncio.sleep(0)
        waits[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waits[0]
        await asyncio.to_thread(complete, registry, leader)
        assert all(reply.cached_response_bytes == b"response" for reply in await asyncio.gather(*waits[1:]))
        assert await registry.wait_for_leader_async(str(follower.scoped_key_hash), timeout_s=0) is None
        assert start(registry).action == "replayed_cached"

    asyncio.run(run())
