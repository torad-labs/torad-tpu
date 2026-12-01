"""Admission must remain work-conserving, budget-safe, and fair across tenants."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import qos_aging_admission_queue as admission
from models.inkling2_small.serving.qos_aging_admission_queue import StarvationFreeQoSAdmissionQueueV3


def test_fresh_tier_priority_beats_a_short_standard_backlog():
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 100)
    for index in range(20):
        queue.enqueue(f"standard-{index}", "bulk", qos_tier="standard", uncached_tokens=10)
    queue.enqueue("background", "offline", qos_tier="background", uncached_tokens=1)
    queue.enqueue("interactive", "human", uncached_tokens=120_000)
    queue.enqueue("critical", "urgent", qos_tier="critical", uncached_tokens=200_000)

    critical = queue.pop_next()
    interactive = queue.pop_next()
    normal = queue.pop_next()
    assert [p.ticket.request_id for p in (critical, interactive, normal)] == [
        "critical", "interactive", "standard-0",
    ]
    assert critical.wait_ms == critical.starvation_escalated == 0
    assert critical.effective_score > interactive.effective_score > normal.effective_score


def test_aging_promotes_a_long_waiting_standard_ticket_before_the_hard_ceiling():
    clock = [100.0]
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: clock[0])
    queue.enqueue("old-long", "batch", qos_tier="standard", uncached_tokens=120_000)
    clock[0] += 14
    queue.enqueue("fresh", "human", uncached_tokens=10)
    decision = queue.pop_next()
    assert decision.ticket.request_id == "old-long"
    assert decision.wait_ms == 14_000
    assert decision.effective_score >= 25 + (14 / 2) ** 2
    assert not decision.starvation_escalated


def test_hard_escalation_is_oldest_first_even_across_qos_and_ignores_deficit():
    clock = [0.0]
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: clock[0], tenant_quantum_tokens=4)
    queue.enqueue("old", "offline", qos_tier="background", uncached_tokens=120_000)
    clock[0] = 1
    queue.enqueue("second", "human", qos_tier="critical", uncached_tokens=1)
    queue.enqueue("tied", "urgent", qos_tier="critical", uncached_tokens=1)
    clock[0] = 16
    queue.enqueue("fresh", "human", qos_tier="critical", uncached_tokens=1)

    decisions = [queue.pop_next() for _ in range(4)]
    assert [p.ticket.request_id for p in decisions] == ["old", "second", "tied", "fresh"]
    assert [p.starvation_escalated for p in decisions] == [True, True, True, False]
    assert [p.wait_ms for p in decisions] == [16_000, 15_000, 15_000, 0]
    assert queue.stats()["starvation_escalations"] == 3


def test_budget_remains_hard_but_an_escalated_ticket_wins_once_it_fits():
    clock = [0.0]
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: clock[0])
    queue.enqueue("large", "long", qos_tier="standard", uncached_tokens=120_000)
    clock[0] = 15
    queue.enqueue("small", "human", uncached_tokens=2_000)
    assert queue.pop_next(max_uncached_tokens_budget=0) is None
    assert queue.pop_next(max_uncached_tokens_budget=2_000).ticket.request_id == "small"
    assert queue.pop_next(max_uncached_tokens_budget=119_999) is None
    queue.enqueue("new", "human", qos_tier="critical", uncached_tokens=1)
    first = queue.pop_next(max_uncached_tokens_budget=120_000)
    assert first.ticket.request_id == "large" and first.starvation_escalated
    assert queue.pop_next().ticket.request_id == "new"
    assert queue.pop_next() is None


def test_a_single_fresh_peer_gets_a_turn_beside_a_noisy_tenant():
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 100)
    for index in range(20):
        queue.enqueue(f"busy-{index}", "busy", uncached_tokens=100)
    queue.enqueue("peer", "quiet", uncached_tokens=1024)
    assert queue.pop_next().ticket.request_id == "busy-0"
    assert queue.pop_next().ticket.request_id == "peer"
    assert queue.pop_next().ticket.request_id == "busy-1"


def test_deficit_is_in_tokens_and_accumulates_without_blocking_other_work():
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 0, tenant_quantum_tokens=4)
    queue.enqueue("large", "big", uncached_tokens=11)
    for index in range(10):
        queue.enqueue(f"small-{index}", "tiny", uncached_tokens=2)
    assert [queue.pop_next().ticket.request_id for _ in range(4)] == ["small-0", "small-1", "large", "small-2"]

    alone = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 0, tenant_quantum_tokens=1)
    alone.enqueue("huge", "only", uncached_tokens=10**12)
    assert alone.pop_next().ticket.request_id == "huge"


def test_short_suffix_breaks_ties_within_tenant_without_bypassing_qos():
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 10)
    queue.enqueue("long", "same", uncached_tokens=10_000)
    queue.enqueue("short", "same", uncached_tokens=1)
    queue.enqueue("standard", "same", qos_tier="standard", uncached_tokens=1)
    assert [queue.pop_next().ticket.request_id for _ in range(3)] == ["short", "long", "standard"]


def test_cancel_capacity_and_stats_reflect_only_queued_requests():
    clock = [20.0]
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: clock[0], max_queue_depth=2)
    payload = object()
    ticket = queue.enqueue("cancelled", "left", payload=payload)
    clock[0] += 1
    queue.enqueue("keep", "right", qos_tier="standard")
    with pytest.raises(ValueError):
        queue.enqueue("keep", "right")
    with pytest.raises(BufferError):
        queue.enqueue("full", "third")
    clock[0] += 2
    assert ticket.payload is payload and ticket.enqueued_at == 20
    assert queue.stats() == {
        "queued_total": 2, "queued_by_tier": {"critical": 0, "interactive": 1, "standard": 1, "background": 0},
        "active_tenants": 2, "popped_total": 0, "cancelled_total": 0, "starvation_escalations": 0,
        "max_current_wait_ms": 3000,
    }
    assert queue.cancel("cancelled") and not queue.cancel("cancelled")
    new = queue.enqueue("new", "right")
    assert queue.stats()["active_tenants"] == 1
    assert queue.stats()["max_current_wait_ms"] == 2000
    assert queue.pop_next().ticket == new
    assert queue.stats()["popped_total"] == queue.stats()["cancelled_total"] == 1


@pytest.mark.parametrize("options", [
    {"max_queue_depth": 0}, {"tenant_quantum_tokens": 0}, {"aging_quantum_s": 0},
    {"aging_quantum_s": float("nan")}, {"max_wait_before_escalation_s": -1},
])
def test_invalid_queue_configuration(options):
    with pytest.raises(ValueError):
        StarvationFreeQoSAdmissionQueueV3(**options)


def test_invalid_requests_do_not_take_queue_capacity():
    queue = StarvationFreeQoSAdmissionQueueV3()
    for request_id, tenant_id, tier, tokens in (
        ("", "ok", "standard", 1), ("ok", " ", "standard", 1),
        ("ok", "tenant", "unknown", 1), ("ok", "tenant", "standard", 0),
        ("ok", "tenant", "standard", 1.25), ("ok", "tenant", "standard", True),
    ):
        with pytest.raises(ValueError):
            queue.enqueue(request_id, tenant_id, qos_tier=tier, uncached_tokens=tokens)
    assert queue.stats()["queued_total"] == 0


def test_concurrent_enqueues_and_pops_do_not_duplicate_or_lose_tickets():
    queue = StarvationFreeQoSAdmissionQueueV3(clock=lambda: 100, max_queue_depth=128)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda index: queue.enqueue(str(index), str(index % 8)), range(128)))
        decisions = list(pool.map(lambda _: queue.pop_next(), range(128)))
    assert {p.ticket.request_id for p in decisions} == set(map(str, range(128)))
    stats = queue.stats()
    assert stats["popped_total"] == 128
    assert stats["queued_total"] == stats["active_tenants"] == stats["max_current_wait_ms"] == 0


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "qos_aging_admission_queue.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(admission.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
