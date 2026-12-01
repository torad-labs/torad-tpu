"""Exercise admission, dispatch and accounting through the public shaper API."""

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import tenant_qos_shaper as qos


OPEN = {"active_slots_used": 0, "free_kv_pages": 3648}
RESERVED_PAGES = 438  # ceil(3648 * 0.12)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize(
    ("priority", "tier"),
    [
        ("interactive", "interactive"),
        ("HIGH", "interactive"),
        ("lead", "interactive"),
        ("foreground", "interactive"),
        ("background", "background"),
        (" BATCH ", "background"),
        ("low", "background"),
        ("subagent_bulk", "background"),
        ("standard", "standard"),
        ("unknown", "standard"),
    ],
)
def test_classifies_priority_aliases(priority, tier):
    assert qos.classify_qos_tier({"X-QoS-Tier": priority}) == ("default", tier)


def test_header_tenant_and_canonical_priority_override_body():
    assert qos.classify_qos_tier(
        {"X-Tenant-ID": " Team-A ", "X-Torad-Priority": "lead", "x-qos-tier": "low"},
        {"user": "body-user", "metadata": {"priority": "low"}},
    ) == ("Team-A", "interactive")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"User": "u", "Metadata": {"User_ID": "m", "Priority": "batch"}}, ("u", "background")),
        ({"metadata": {"user_id": "m", "qos_tier": "high"}}, ("m", "interactive")),
        ({"service_tier": "low", "metadata": ["not a mapping"]}, ("default", "background")),
        ({"user": {}, "metadata": {"priority": 3}}, ("default", "standard")),
        (None, ("default", "standard")),
    ],
)
def test_classifies_body_and_ignores_malformed_fields(body, expected):
    assert qos.classify_qos_tier({"x-tenant-id": "  "}, body) == expected


def test_background_swarm_stops_at_tenant_cap_and_interactive_starts():
    shaper = qos.TenantQoSShaperV3()
    for i in range(16):
        shaper.enqueue(f"swarm-{i}", "team", "background", prompt_tokens=8 * 1024)
    started = [shaper.pop_next_runnable(**OPEN) for _ in range(8)]
    assert all(t is not None for t in started)
    assert shaper.pop_next_runnable(**OPEN) is None
    hold = shaper.check_arrival("team", "background", prompt_tokens=16, **OPEN)
    assert hold.admit_to_queue and not hold.can_start_immediately
    assert hold.reason == "tenant_concurrency_cap"
    verdict = shaper.check_arrival("team", "interactive", prompt_tokens=16, **OPEN)
    assert verdict.admit_to_queue and verdict.can_start_immediately
    shaper.enqueue("lead", "team", "interactive", prompt_tokens=16)
    assert shaper.pop_next_runnable(**OPEN).request_id == "lead"


def test_background_tenants_fill_all_28_unreserved_slots():
    shaper = qos.TenantQoSShaperV3()
    for i in range(32):
        shaper.enqueue(str(i), f"team-{i % 4}", "background", prompt_tokens=1024)
    for _ in range(28):
        assert shaper.pop_next_runnable(**OPEN) is not None
    assert shaper.pop_next_runnable(**OPEN) is None
    for i in range(4):
        shaper.enqueue(f"lead-{i}", "lead", "interactive", prompt_tokens=1024)
        assert shaper.pop_next_runnable(**OPEN).qos_tier == "interactive"
    full = shaper.check_arrival("lead", "interactive", prompt_tokens=1, **OPEN)
    assert full.admit_to_queue and not full.can_start_immediately


def test_uses_externally_occupied_slots_even_with_empty_shaper():
    shaper = qos.TenantQoSShaperV3()
    assert shaper.check_arrival(
        "b", "background", prompt_tokens=1, active_slots_used=27, free_kv_pages=3648,
    ).can_start_immediately
    hold = shaper.check_arrival(
        "b", "background", prompt_tokens=1, active_slots_used=28, free_kv_pages=3648,
    )
    assert hold.reason == "reserved_headroom_hold" and not hold.can_start_immediately


@pytest.mark.parametrize(
    ("prompt", "cached", "free", "admitted"),
    [
        (1024, 0, RESERVED_PAGES + 1, True),
        (1025, 0, RESERVED_PAGES + 1, False),
        (2048, 1024, RESERVED_PAGES + 1, True),
        (1100, 100, RESERVED_PAGES + 1, False),  # cached mid-page, append needs a private tail
        (1024, 4096, RESERVED_PAGES, True),  # an overestimate never creates extra free pages
        (1024, 4096, RESERVED_PAGES - 1, False),
    ],
)
def test_page_reserve_uses_incremental_kv_cost(prompt, cached, free, admitted):
    shaper = qos.TenantQoSShaperV3()
    verdict = shaper.check_arrival(
        "background", "background", prompt_tokens=prompt, estimated_cached_tokens=cached,
        active_slots_used=0, free_kv_pages=free,
    )
    assert verdict.admit_to_queue and verdict.can_start_immediately is admitted
    assert verdict.reason == ("ok" if admitted else "reserved_headroom_hold")


def test_dispatch_claims_pages_until_allocator_acknowledges_start():
    shaper = qos.TenantQoSShaperV3()
    shaper.enqueue("a", "a", "background", prompt_tokens=1024)
    shaper.enqueue("b", "b", "background", prompt_tokens=1024)
    resources = {"active_slots_used": 0, "free_kv_pages": RESERVED_PAGES + 1}
    assert shaper.pop_next_runnable(**resources).request_id == "a"
    assert shaper.pop_next_runnable(**resources) is None
    shaper.on_request_started("a", "a", "background")
    resources = {"active_slots_used": 1, "free_kv_pages": RESERVED_PAGES}
    assert shaper.pop_next_runnable(**resources) is None
    shaper.enqueue("lead", "a", "interactive", prompt_tokens=1024)
    assert shaper.pop_next_runnable(**resources).request_id == "lead"


def test_interactive_cannot_start_when_actual_pages_are_unavailable():
    shaper = qos.TenantQoSShaperV3()
    verdict = shaper.check_arrival("a", "interactive", prompt_tokens=1025,
                                   active_slots_used=0, free_kv_pages=1)
    assert verdict.admit_to_queue and not verdict.can_start_immediately


def test_tenant_limit_counts_mixed_tier_active_slots():
    shaper = qos.TenantQoSShaperV3()
    for i in range(16):
        tier = "background" if i < 8 else "standard"
        shaper.on_request_started(str(i), "team", tier)
    blocked = shaper.check_arrival("team", "standard", prompt_tokens=1, **OPEN)
    assert blocked.reason == "tenant_concurrency_cap"
    assert shaper.check_arrival("other", "standard", prompt_tokens=1, **OPEN).can_start_immediately
    shaper.on_request_finished("0", "other")
    assert not shaper.check_arrival("team", "standard", prompt_tokens=1, **OPEN).can_start_immediately
    shaper.on_request_finished("0", "team")
    assert shaper.check_arrival("team", "standard", prompt_tokens=1, **OPEN).can_start_immediately


def test_configured_per_tier_cap_can_tighten_tenant_default():
    shaper = qos.TenantQoSShaperV3(max_active_per_tier={"background": 1})
    shaper.on_request_started("a", "team", "background")
    assert shaper.check_arrival("team", "background", prompt_tokens=1, **OPEN).reason == (
        "tenant_concurrency_cap"
    )


def test_strict_priority_before_aging_even_for_expensive_interactive():
    clock = Clock()
    shaper = qos.TenantQoSShaperV3(clock=clock)
    for tier, tokens in [("background", 1), ("standard", 2), ("interactive", 1024)]:
        shaper.enqueue(tier, tier, tier, prompt_tokens=tokens)
    clock.now = 15.0
    assert [shaper.pop_next_runnable(**OPEN).qos_tier for _ in range(3)] == [
        "interactive", "standard", "background",
    ]


def test_aging_serves_oldest_eligible_lower_tier_even_with_interactive_queued():
    clock = Clock()
    shaper = qos.TenantQoSShaperV3(clock=clock)
    shaper.enqueue("old", "a", "background", prompt_tokens=512)
    clock.now = 1
    shaper.enqueue("later", "b", "standard", prompt_tokens=8)
    clock.now = 17
    shaper.enqueue("new", "c", "interactive", prompt_tokens=1)
    assert [shaper.pop_next_runnable(**OPEN).request_id for _ in range(3)] == [
        "old", "later", "new",
    ]


def test_aged_background_still_cannot_touch_interactive_reserve():
    clock = Clock()
    shaper = qos.TenantQoSShaperV3(clock=clock)
    shaper.enqueue("old", "team", "background", prompt_tokens=1024)
    clock.now = 100
    shaper.enqueue("lead", "team", "interactive", prompt_tokens=1024)
    resources = {"active_slots_used": 28, "free_kv_pages": RESERVED_PAGES}
    assert shaper.pop_next_runnable(**resources).request_id == "lead"
    assert shaper.pop_next_runnable(**resources) is None


def test_skips_ineligible_large_prompt_to_use_available_capacity():
    shaper = qos.TenantQoSShaperV3()
    shaper.enqueue("large", "team", "standard", prompt_tokens=2048)
    shaper.enqueue("small", "team", "standard", prompt_tokens=1024, payload={"id": "small"})
    ticket = shaper.pop_next_runnable(active_slots_used=0, free_kv_pages=RESERVED_PAGES + 1)
    assert (ticket.request_id, ticket.payload) == ("small", {"id": "small"})


def test_virtual_finish_scales_equal_work_by_default_tier_weights():
    shaper = qos.TenantQoSShaperV3()
    tags = [
        shaper.enqueue(t, t, t, prompt_tokens=2000, estimated_cached_tokens=1000).virtual_finish_tag
        for t in ("interactive", "standard", "background")
    ]
    assert tags == pytest.approx([262.5, 525, 1050])


def test_dispatch_balances_burst_even_before_token_usage_is_reported():
    shaper = qos.TenantQoSShaperV3()
    for i in range(3):
        shaper.enqueue(f"a-{i}", "a", "standard", prompt_tokens=100)
    for i in range(2):
        shaper.enqueue(f"b-{i}", "b", "standard", prompt_tokens=100)
    assert [shaper.pop_next_runnable(**OPEN).tenant_id for _ in range(5)] == ["a", "b", "a", "b", "a"]


def test_live_tokens_change_order_of_existing_tickets():
    shaper = qos.TenantQoSShaperV3()
    shaper.enqueue("a", "a", "standard", prompt_tokens=80, estimated_cached_tokens=80)
    shaper.enqueue("b", "b", "standard", prompt_tokens=70)
    shaper.on_tokens_served("a", "standard", uncached_prefill_tokens=10,
                            cached_prefill_tokens=80, decode_tokens=20)
    assert shaper.pop_next_runnable(**OPEN).request_id == "b"
    assert shaper.stats()["total_weighted_virtual_tokens_served"] == pytest.approx(94)


def test_service_decays_each_half_life_and_recovers_after_idle():
    clock = Clock()
    shaper = qos.TenantQoSShaperV3(clock=clock)
    shaper.on_tokens_served("old", "standard", uncached_prefill_tokens=1280)
    clock.now = 30
    once = shaper.enqueue("once", "old", "standard", prompt_tokens=64)
    assert once.virtual_finish_tag == pytest.approx((640 + 64) / 2)
    clock.now = 60
    twice = shaper.enqueue("twice", "old", "standard", prompt_tokens=64)
    assert twice.virtual_finish_tag == pytest.approx((320 + 64) / 2)
    assert shaper.pop_next_runnable(**OPEN).request_id == "once"
    assert shaper.pop_next_runnable(**OPEN).request_id == "twice"
    shaper.on_request_finished("once", "old")
    shaper.on_request_finished("twice", "old")
    clock.now = 300
    shaper.enqueue("recent", "new", "standard", prompt_tokens=100)
    shaper.enqueue("recovered", "old", "standard", prompt_tokens=10)
    assert shaper.pop_next_runnable(**OPEN).request_id == "recovered"
    assert shaper.stats()["total_weighted_virtual_tokens_served"] == 1280


def test_tenant_429_retry_tracks_weighted_backlog_and_interactive_bypasses():
    def retry_for(prompt_tokens, cached_tokens):
        shaper = qos.TenantQoSShaperV3(max_queued_per_tenant=2)
        for i, tier in enumerate(("background", "standard")):
            shaper.enqueue(str(i), "tenant", tier, prompt_tokens=prompt_tokens,
                           estimated_cached_tokens=cached_tokens)
        verdict = shaper.check_arrival("tenant", "background", prompt_tokens=16, **OPEN)
        assert not verdict.admit_to_queue and not verdict.can_start_immediately
        assert verdict.reason == "tenant_queue_overflow"
        assert verdict.retry_after_s > 0
        assert shaper.check_arrival("tenant", "interactive", prompt_tokens=16, **OPEN).admit_to_queue
        return verdict.retry_after_s

    assert retry_for(32_000, 0) > retry_for(32_000, 32_000)


def test_enqueue_rechecks_caps_atomically_and_global_cap_rejects_interactive():
    shaper = qos.TenantQoSShaperV3(max_queued_per_tenant=1, max_global_queued=2)
    shaper.enqueue("b", "team", "background", prompt_tokens=16)
    with pytest.raises(qos.QueueFullError) as rejected:
        shaper.enqueue("extra", "team", "standard", prompt_tokens=16)
    assert rejected.value.verdict.reason == "tenant_queue_overflow"
    shaper.enqueue("lead", "team", "interactive", prompt_tokens=16)
    verdict = shaper.check_arrival("other", "interactive", prompt_tokens=16, **OPEN)
    assert not verdict.admit_to_queue and verdict.reason == "global_queue_overflow"
    assert verdict.retry_after_s > 0
    assert shaper.stats()["rejections_429"] == 2


def test_duplicate_notifications_do_not_leak_slots_and_stats_are_snapshots():
    shaper = qos.TenantQoSShaperV3()
    shaper.enqueue("a", "team", "standard", prompt_tokens=16)
    shaper.enqueue("b", "team", "background", prompt_tokens=16)
    assert shaper.pop_next_runnable(**OPEN).request_id == "a"
    shaper.on_request_started("a", "team", "standard")
    shaper.on_request_started("a", "team", "standard")
    shaper.check_arrival("other", "background", prompt_tokens=1,
                         active_slots_used=28, free_kv_pages=3648)
    snapshot = shaper.stats()
    assert snapshot["active_by_tenant"] == {"team": 1}
    assert snapshot["active_by_tier"]["standard"] == 1
    assert snapshot["queued_by_tenant"] == {"team": 1}
    assert snapshot["queued_by_tier"]["background"] == 1
    assert snapshot["headroom_holds"] == 1
    shaper.on_request_finished("a", "team")
    shaper.on_request_finished("a", "team")
    assert shaper.stats()["active_by_tenant"] == {}
    assert snapshot["active_by_tenant"] == {"team": 1}


def test_16_threads_cannot_overfill_queues_or_claim_reserved_pages():
    shaper = qos.TenantQoSShaperV3(max_queued_per_tenant=24)
    barrier = threading.Barrier(16)

    def submit(worker):
        barrier.wait()
        accepted = set()
        for i in range(8):
            req = f"{worker}-{i}"
            try:
                shaper.enqueue(req, "team", "background", prompt_tokens=1024)
            except qos.QueueFullError as exc:
                assert exc.verdict.reason == "tenant_queue_overflow"
            else:
                accepted.add(req)
        return accepted

    free = {"active_slots_used": 0, "free_kv_pages": RESERVED_PAGES + 4}

    def dispatch(_):
        barrier.wait()
        ticket = shaper.pop_next_runnable(**free)
        if ticket is not None:
            shaper.on_tokens_served(ticket.tenant_id, ticket.qos_tier, decode_tokens=1)
            return ticket.request_id

    with ThreadPoolExecutor(max_workers=16) as pool:
        accepted = set.union(*pool.map(submit, range(16)))
        claims = [req for req in pool.map(dispatch, range(16)) if req is not None]
        assert len(accepted) == 24
        assert len(claims) == len(set(claims)) == 4
        assert set(claims) <= accepted
        assert shaper.stats()["rejections_429"] == 104
        assert shaper.stats()["total_weighted_virtual_tokens_served"] == 16
        list(pool.map(lambda req: shaper.on_request_finished(req, "team"), claims))
    assert shaper.stats()["active_by_tenant"] == {}
    assert shaper.stats()["queued_by_tenant"] == {"team": 20}


def test_cython_translates_shaper(tmp_path):
    pytest.importorskip("Cython")
    output = tmp_path / "tenant_qos_shaper.c"
    subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(qos.__file__))],
        check=True, capture_output=True, text=True,
    )
    assert output.stat().st_size > 0
