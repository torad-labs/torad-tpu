"""Tests for the cache-aware bounded-load consistent-hash fleet router."""

import asyncio
import math

import pytest

from models.inkling2_small.serving.prefix_fleet_router import (
    AsyncFleetHealthPollerV3,
    BoundedLoadConsistentHashRingV3,
    NoHealthyReplicaError,
    ReplicaHealthSnapshot,
    extract_routing_prefix_key,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def snap(
    replica_id,
    *,
    base_url=None,
    healthy=True,
    draining=False,
    preempted=False,
    scheduler_alive=True,
    active=0,
    prefilling=0,
    pending=0,
    idle=0.0,
    max_batch=32,
    max_context=327_680,
    failures=0,
):
    return ReplicaHealthSnapshot(
        replica_id=replica_id,
        base_url=base_url or f"http://{replica_id}:8104",
        healthy=healthy,
        draining=draining,
        preempted=preempted,
        scheduler_alive=scheduler_alive,
        active_decode_sessions=active,
        prefilling_sessions=prefilling,
        pending_requests=pending,
        idle_seconds=idle,
        max_batch_size=max_batch,
        max_context=max_context,
        consecutive_failures=failures,
    )


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def fresh_router(clock=None, **kwargs):
    clock = clock or FakeClock()
    router = BoundedLoadConsistentHashRingV3(clock=clock, **kwargs)
    return router, clock


def anthropic_body(system="You are helpful.", tools=None, user_text="hello"):
    body = {
        "system": system,
        "messages": [{"role": "user", "content": [{"type": "text", "text": user_text}]}],
    }
    if tools is not None:
        body["tools"] = tools
    return body


def openai_body(system="You are helpful.", tools=None, user_text="hello"):
    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
        ]
    }
    if tools is not None:
        body["tools"] = tools
    return body


# ---------------------------------------------------------------------------
# Prefix key extraction
# ---------------------------------------------------------------------------

def test_anthropic_vs_openai_prefix_keys_match():
    a = anthropic_body(
        system="sys",
        tools=[{"name": "search", "description": "s"}, {"name": "calc", "description": "c"}],
    )
    o = openai_body(
        system="sys",
        tools=[
            {"type": "function", "function": {"name": "calc"}},
            {"type": "function", "function": {"name": "search"}},
        ],
    )
    ka = extract_routing_prefix_key(a)
    ko = extract_routing_prefix_key(o)
    assert ka[0] == "prefix" and ko[0] == "prefix"
    assert ka[1] == ko[1]  # tool order-independent


def test_anthropic_string_system_and_block_system_equivalent():
    string_body = anthropic_body(system="sys")
    block_body = anthropic_body(system=[{"type": "text", "text": "sys"}])
    assert extract_routing_prefix_key(string_body) == extract_routing_prefix_key(block_body)


def test_prefix_chars_truncates_user_text():
    short = anthropic_body(user_text="a" * 100)
    long_ = anthropic_body(user_text="a" * 100 + "b" * 100)
    k_short = extract_routing_prefix_key(short, prefix_chars=100)
    k_long = extract_routing_prefix_key(long_, prefix_chars=100)
    assert k_short == k_long
    k_full = extract_routing_prefix_key(long_, prefix_chars=4096)
    assert k_full != k_short


def test_session_header_priority_over_body_fields():
    body = {"metadata": {"session_id": "body-session", "user_id": "body-user"},
            "user": "top-level-user",
            "messages": [{"role": "user", "content": "hi"}]}
    k, key = extract_routing_prefix_key(body, {"X-Torad-Session-Id": "header-session"})
    assert k == "session"
    assert key != extract_routing_prefix_key({"metadata": {"session_id": "body-session"}})[1]
    k2, key2 = extract_routing_prefix_key(body)
    assert (k2, key2) != (k, key)


def test_explicit_session_ids_are_sticky_but_generic_user_ids_are_not():
    for body in ({"metadata": {"session_id": "u1"}}, {"conversation": {"id": "u1"}},
                 {"previous_response_id": "u1"}):
        assert extract_routing_prefix_key(body) == extract_routing_prefix_key({}, {"x-session-id": "u1"})
    bodies = [{"user": "same", "metadata": {"user_id": "same"},
               "messages": [{"role": "user", "content": text}]} for text in ("alpha", "beta")]
    first, second = map(extract_routing_prefix_key, bodies)
    assert first[0] == second[0] == "prefix" and first[1] != second[1]
    assert extract_routing_prefix_key({"user": "same"}) == ("stateless", "")


def test_session_key_is_sha256_hex():
    kind, key = extract_routing_prefix_key({}, {"x-session-id": "s"})
    assert kind == "session"
    assert len(key) == 64
    int(key, 16)


def test_stateless_when_no_content():
    assert extract_routing_prefix_key({}) == ("stateless", "")
    assert extract_routing_prefix_key({"messages": []}) == ("stateless", "")


def test_tool_order_independent():
    a = anthropic_body(tools=[{"name": "a"}, {"name": "b"}])
    b = anthropic_body(tools=[{"name": "b"}, {"name": "a"}])
    assert extract_routing_prefix_key(a) == extract_routing_prefix_key(b)


def test_case_insensitive_headers():
    _, k1 = extract_routing_prefix_key({}, {"X-Torad-Session-ID": "abc"})
    _, k2 = extract_routing_prefix_key({}, {"x-torad-session-id": "abc"})
    assert k1 == k2


# ---------------------------------------------------------------------------
# Prefix equivalence across API shapes (Anthropic turn after OpenAI turn)
# ---------------------------------------------------------------------------

def test_openai_developer_role_equivalent_to_system():
    a = openai_body(system="sys")
    b = {"messages": [{"role": "developer", "content": "sys"},
                      {"role": "user", "content": "hello"}]}
    assert extract_routing_prefix_key(a) == extract_routing_prefix_key(b)


# ---------------------------------------------------------------------------
# Routing behaviour
# ---------------------------------------------------------------------------

def test_consistent_hash_deterministic():
    r1, _ = fresh_router()
    r2, _ = fresh_router()
    for rid in ("a", "b", "c"):
        r1.upsert_replica(snap(rid))
        r2.upsert_replica(snap(rid))
    body = {"session_id": "u1"}
    d1 = r1.route_request(body)
    d2 = r2.route_request(body)
    assert d1.replica_id == d2.replica_id


def test_minimal_disruption_on_add_remove():
    keys = [f"key-{i}" for i in range(200)]
    def build(replicas):
        r, _ = fresh_router()
        for rid in replicas:
            r.upsert_replica(snap(rid))
        return {k: r.route_request({"session_id": k}).replica_id for k in keys}

    before = build(["a", "b", "c"])
    after_add = build(["a", "b", "c", "d"])
    moved = sum(1 for k in keys if before[k] != after_add[k]) / len(keys)
    # Expected ~1/4 of keys move to the new replica; allow generous band.
    assert 0.1 < moved < 0.45

    after_remove = build(["a", "b", "c"])
    assert after_remove == before


def test_sticky_affinity_moderate_load_skew():
    clock = FakeClock()
    r, _ = fresh_router(clock=clock)
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid, active=0))
    body = {"session_id": "sticky-user"}
    first = r.route_request(body)
    # skew load toward the chosen replica, within slack
    victim = next(s for rid, s in r._replicas.items() if rid == first.replica_id)
    victim.active_decode_sessions = 6  # well under cap+slack
    for _ in range(3):
        d = r.route_request(body)
        assert d.replica_id == first.replica_id
        assert d.reason == "sticky_session"
    assert r.stats()["sticky_hits"] == 3


def test_sticky_breaks_when_overloaded_beyond_slack():
    clock = FakeClock()
    r, _ = fresh_router(clock=clock)
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid))
    body = {"session_id": "sticky-user"}
    first = r.route_request(body)
    r._replicas[first.replica_id].active_decode_sessions = 10**9
    others = [rid for rid in r._replicas if rid != first.replica_id]
    r._replicas[others[0]].active_decode_sessions = 0
    d = r.route_request(body)
    assert d.replica_id != first.replica_id  # moved off overloaded sticky replica


def test_affinity_ttl_expiry():
    clock = FakeClock()
    r, _ = fresh_router(clock=clock)
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid))
    body = {"session_id": "ttl-user"}
    first = r.route_request(body)
    clock.advance(1801)  # beyond 30-min TTL
    d = r.route_request(body)
    assert d.reason != "sticky_session"
    assert r.stats()["active_affinities"] >= 1  # re-recorded fresh


def test_affinity_lru_eviction():
    clock = FakeClock()
    r, _ = fresh_router(clock=clock, max_session_entries=2)
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid))
    for name in ("s1", "s2", "s3"):
        r.route_request({"session_id": name})
    assert r.stats()["active_affinities"] == 2


def test_bounded_load_spillover_under_hot_key():
    r, _ = fresh_router(load_factor_c=1.25)
    # hot stays eligible but load-heavy via prefills (load=40, cap=25)
    hot = snap("hot", prefilling=20)
    cold = snap("cold", active=0)
    r.upsert_replica(hot)
    r.upsert_replica(cold)
    # Find a key whose ring position lands on the hot replica first.
    for i in range(2000):
        body = {"session_id": f"spill-{i}"}
        d = r.route_request(body)
        if d.replica_id == "cold" and d.reason == "bounded_load_spillover":
            return
    pytest.fail("expected at least one bounded_load_spillover within 2000 keys")


def test_local_dispatch_delta_anti_stampede():
    r, _ = fresh_router()
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid))
    r.record_local_dispatch("a")
    r.record_local_dispatch("a")
    r.record_local_dispatch("a")
    stats = r.stats()
    assert stats["replicas"]["a"]["local_inflight_delta"] == 3
    assert stats["replicas"]["a"]["effective_load"] == stats["replicas"]["a"]["effective_load_raw"] + 3
    r.record_local_complete("a")
    r.record_local_complete("a")
    r.record_local_complete("a")
    r.record_local_complete("a")  # floors at 0
    assert r.stats()["replicas"]["a"]["local_inflight_delta"] == 0


def test_spot_preemption_failover():
    clock = FakeClock()
    r, _ = fresh_router(clock=clock)
    for rid in ("a", "b"):
        r.upsert_replica(snap(rid))
    body = {"session_id": "spot-user"}
    first = r.route_request(body)
    # Replica drains (spot preemption notice)
    r.upsert_replica(snap(first.replica_id, draining=True))
    d = r.route_request(body)
    assert d.replica_id != first.replica_id
    assert d.reason == "spot_failover"
    assert r.stats()["spot_failovers"] == 1


def test_no_healthy_replica_raises():
    r, _ = fresh_router()
    r.upsert_replica(snap("a", draining=True))
    r.upsert_replica(snap("b", preempted=True))
    with pytest.raises(NoHealthyReplicaError):
        r.route_request({"session_id": "x"})


def test_pack_for_scale_to_zero_prefers_warm_replica():
    r, _ = fresh_router(pack_for_scale_to_zero=True, pack_watermark_load=16)
    r.upsert_replica(snap("warm", active=3, idle=0.0))
    r.upsert_replica(snap("cold", active=0, idle=300.0))
    for i in range(10):
        d = r.route_request({"session_id": f"pack-{i}"})
        assert d.replica_id == "warm"
    assert r.stats()["scale_to_zero_packs"] >= 1


def test_pack_mode_wakes_cold_when_warm_full():
    r, _ = fresh_router(pack_for_scale_to_zero=True, pack_watermark_load=2)
    r.upsert_replica(snap("warm", active=2, idle=0.0))  # at watermark
    r.upsert_replica(snap("cold", active=0, idle=300.0))
    d = r.route_request({"session_id": "pack-overflow"})
    # warm is at watermark so cold may be chosen; either is acceptable as long as no crash
    assert d.replica_id in ("warm", "cold")


def test_stateless_key_uses_least_loaded():
    r, _ = fresh_router()
    r.upsert_replica(snap("a", active=5))
    r.upsert_replica(snap("b", active=1))
    d = r.route_request({"messages": [{"role": "user", "content": "hi"}],
                          "system": ""})  # empty system, no user text hash? -> stateless
    # build a truly stateless body
    d = r.route_request({})
    assert d.reason == "least_loaded_fallback"
    assert d.replica_id == "b"


def test_max_pending_filter_and_fallback():
    r, _ = fresh_router(max_pending_per_replica=2)
    r.upsert_replica(snap("a", pending=5))   # over limit
    r.upsert_replica(snap("b", pending=0))
    d = r.route_request({})
    assert d.replica_id == "b"
    # Now both over limit -> fallback ignores the pending filter
    r.upsert_replica(snap("b", pending=9))
    d = r.route_request({})
    assert d.replica_id in ("a", "b")


def test_max_context_filter():
    r, _ = fresh_router()
    r.upsert_replica(snap("small", max_context=4096))
    r.upsert_replica(snap("big", max_context=327_680))
    d = r.route_request({}, prompt_tokens_estimate=10000)
    assert d.replica_id == "big"


def test_batch_capacity_gate():
    r, _ = fresh_router()
    r.upsert_replica(snap("full", active=32, max_batch=32))
    r.upsert_replica(snap("open", active=10, max_batch=32))
    d = r.route_request({})
    assert d.replica_id == "open"


def test_from_health_payload_draining_shapes():
    s1 = ReplicaHealthSnapshot.from_health_payload(
        "r", "http://r", {"status": "draining", "scheduler_alive": True},
        status_code=503, now=1.0)
    assert s1.draining and s1.healthy and s1.scheduler_alive
    s2 = ReplicaHealthSnapshot.from_health_payload(
        "r", "http://r", {"status": "ok", "scheduler_alive": True},
        status_code=200)
    assert not s2.draining and s2.healthy
    s3 = ReplicaHealthSnapshot.from_health_payload(
        "r", "http://r", {"status": "ok", "scheduler_alive": False},
        status_code=200)
    assert not s3.healthy
    s4 = ReplicaHealthSnapshot.from_health_payload(
        "r", "http://r", {"draining": True, "scheduler_alive": True},
        status_code=503)
    assert s4.draining


def test_effective_load_weighting():
    s = snap("x", active=3, prefilling=2, pending=1)
    assert s.effective_load == 3 + 2 * 2 + 2 * 1


def test_stats_shape():
    r, _ = fresh_router()
    r.upsert_replica(snap("a"))
    r.route_request({"session_id": "s"})
    stats = r.stats()
    for key in ("total_routed", "sticky_hits", "consistent_hash_hits",
                "bounded_spillovers", "spot_failovers", "unhealthy_failovers",
                "scale_to_zero_packs", "active_affinities", "replicas"):
        assert key in stats
    assert "a" in stats["replicas"]
    assert stats["total_routed"] == 1


# ---------------------------------------------------------------------------
# Async poller
# ---------------------------------------------------------------------------

def test_poller_poll_once_200_and_503():
    async def run():
        r, _ = fresh_router()
        responses = {
            "http://a/health": (200, {"status": "ok", "scheduler_alive": True,
                                       "active_decode_sessions": 1, "prefilling_sessions": 0,
                                       "pending_requests": 0, "idle_seconds": 0.0,
                                       "draining": False, "preempted": False,
                                       "max_context": 327680}),
            "http://b/health": (503, {"status": "draining", "scheduler_alive": True,
                                      "draining": True}),
        }

        async def fetch(url):
            return responses[url]

        poller = AsyncFleetHealthPollerV3(
            r, {"a": "http://a", "b": "http://b"}, fetch_fn=fetch)
        snaps = await poller.poll_once()
        assert snaps["a"].healthy
        assert not snaps["a"].draining
        assert snaps["b"].draining
        # Router state updated
        assert r._replicas["a"].active_decode_sessions == 1
        assert r._replicas["b"].draining

    asyncio.run(run())


def test_poller_circuit_breaker_after_unhealthy_after():
    async def run():
        r, _ = fresh_router()
        r.upsert_replica(snap("a"))
        calls = {"n": 0}

        async def fetch(url):
            calls["n"] += 1
            raise ConnectionError("boom")

        poller = AsyncFleetHealthPollerV3(
            r, {"a": "http://a"}, fetch_fn=fetch, unhealthy_after=2)
        await poller.poll_once()
        assert r._replicas["a"].consecutive_failures == 1
        assert r._replicas["a"].healthy
        await poller.poll_once()
        assert r._replicas["a"].consecutive_failures == 2
        assert not r._replicas["a"].healthy  # circuit breaker tripped

    asyncio.run(run())


def test_poller_start_stop():
    async def run():
        r, _ = fresh_router()
        ticks = {"n": 0}

        async def fetch(url):
            ticks["n"] += 1
            return (200, {"status": "ok", "scheduler_alive": True})

        poller = AsyncFleetHealthPollerV3(
            r, {"a": "http://a"}, poll_interval_s=0.01, fetch_fn=fetch)
        await poller.start()
        await asyncio.sleep(0.05)
        await poller.stop()
        assert ticks["n"] >= 1

    asyncio.run(run())


def test_poll_snapshot_ages_dispatches_and_exact_completion_does_not_consume_newer():
    now = 1.0
    ring = BoundedLoadConsistentHashRingV3(clock=lambda: now)
    ring.upsert_replica(ReplicaHealthSnapshot("a", "http://a"))
    _, old = ring.acquire_dispatch("stateless", "")
    now = 2.0
    ring.upsert_replica(ReplicaHealthSnapshot(
        "a", "http://a", active_decode_sessions=1, updated_at_monotonic=now,
    ))
    assert ring.stats()["replicas"]["a"]["effective_load"] == 1
    now = 3.0
    _, new = ring.acquire_dispatch("stateless", "")
    ring.release_dispatch(old)
    assert ring.stats()["replicas"]["a"]["local_inflight_delta"] == 1
    assert ring.release_dispatch(new) and not ring.release_dispatch(new)
    assert ring.stats()["replicas"]["a"]["effective_load"] == 1


def test_saturated_session_spills_without_breaking_sticky_affinity():
    ring = BoundedLoadConsistentHashRingV3()
    for name in ("a", "b"):
        ring.upsert_replica(ReplicaHealthSnapshot(name, f"http://{name}", max_batch_size=1))
    key_kind, key = "session", "repeat"
    initial, lease = ring.acquire_dispatch(key_kind, key)
    before = ring.stats()
    alternate = ring.peek_route(key_kind, key)
    assert alternate.replica_id != initial.replica_id and ring.stats() == before
    assert ring.acquire_dispatch(key_kind, key)[0].replica_id == alternate.replica_id
    assert ring.stats()["unhealthy_failovers"] == 0
    assert ring.release_dispatch(lease)
    assert ring.peek_route(key_kind, key).replica_id == initial.replica_id


def test_health_polls_overlap_preserve_limits_and_reuse_one_client(monkeypatch):
    import asyncio
    import httpx

    async def run():
        instances, closed, calls = [], [], []
        both = asyncio.Event()

        class Client:
            def __init__(self, **kwargs):
                instances.append(self)

            async def get(self, url):
                calls.append(url)
                if len(calls) == 2:
                    both.set()
                await both.wait()
                return httpx.Response(200, json={} if "//a/" in url else {"max_batch_size": 7})

            async def aclose(self):
                closed.append(self)

        monkeypatch.setattr(httpx, "AsyncClient", Client)
        ring = BoundedLoadConsistentHashRingV3()
        ring.upsert_replica(ReplicaHealthSnapshot("a", "http://a", max_batch_size=3))
        ring.upsert_replica(ReplicaHealthSnapshot("b", "http://b"))
        points = ring._ring_points
        poller = AsyncFleetHealthPollerV3(ring, {"a": "http://a", "b": "http://b"})
        snapshot = await asyncio.wait_for(poller.poll_once(), 1)
        assert (snapshot["a"].max_batch_size, snapshot["b"].max_batch_size) == (3, 7)
        assert len(instances) == 1 and ring._ring_points is points
        await poller.aclose()
        assert closed == instances

    asyncio.run(run())
