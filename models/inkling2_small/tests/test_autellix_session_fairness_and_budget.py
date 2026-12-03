"""Tests for L3: Autellix session-lineage fairness, strict token/reasoning budgets, and self-ticking governors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil
import threading
import time

import pytest

from models.inkling2_small.serving import (
    live_slo_autotune_loop as autotune_mod,
    memory_pressure_governor as mem_mod,
    qos_aging_admission_queue as queue_mod,
    tenant_qos_shaper as shaper_mod,
    token_budget_reasoning_governor as budget_mod,
)
from models.inkling2_small.serving.live_slo_autotune_loop import (
    ClosedLoopServingGovernorV3,
    ControlTickInputsV3,
)
from models.inkling2_small.serving.memory_pressure_governor import (
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
)
from models.inkling2_small.serving.qos_aging_admission_queue import (
    StarvationFreeQoSAdmissionQueueV3,
)
from models.inkling2_small.serving.tenant_qos_shaper import (
    SessionLineageResolverV3,
    TenantQoSShaperV3,
    classify_qos_and_lineage,
    derive_session_lineage_key,
    split_session_lineage_key,
)
from models.inkling2_small.serving.token_budget_reasoning_governor import (
    ReasoningBudgetPolicyV3,
    TokenBudgetReasoningGovernorV3,
    resolve_effective_token_budget,
)


OPEN = {"active_slots_used": 0, "free_kv_pages": 3648}
THINK, END, MODEL, TEXT, TOOL = 200_005, 200_010, 200_003, 200_004, 200_006


class _Clock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------------------
# 1. Autellix Session-Lineage Derivation, Tenant Isolation & Bounded LRU
# ---------------------------------------------------------------------------
def test_lineage_key_strictly_isolates_verified_tenants_even_on_identical_hints_or_prompts():
    shared_tokens = list(range(10_000, 14_000))
    body = {
        "messages": [
            {"role": "system", "content": "shared system prompt"},
            {"role": "user", "content": "analyze scheduler.py"},
        ]
    }
    k_a = derive_session_lineage_key("tenant-a", session_hint="sess-1", prompt_tokens=shared_tokens, body=body)
    k_b = derive_session_lineage_key("tenant-b", session_hint="sess-1", prompt_tokens=shared_tokens, body=body)
    assert k_a != k_b
    assert split_session_lineage_key(k_a)[0] == "tenant-a"
    assert split_session_lineage_key(k_b)[0] == "tenant-b"

    # Spoofing tenant-a's derived key under tenant-b must NOT collide with tenant-a.
    spoofed = derive_session_lineage_key("tenant-b", session_hint=k_a)
    assert spoofed != k_a
    assert split_session_lineage_key(spoofed)[0] == "tenant-b"

    # Adversarial separator injection cannot collide across tenants.
    inj_1 = derive_session_lineage_key("a::b", session_hint="c")
    inj_2 = derive_session_lineage_key("a", session_hint="b::c")
    assert inj_1 != inj_2


def test_41_local_default_sessions_with_shared_6378_system_prompt_get_distinct_stable_lineages():
    # Simulate 41 Claude Code sessions all arriving under tenant="default" with identical 6378-token system prompt.
    sys_prefix = [42] * 6378
    user_marker = 200_001
    end_marker = 200_010

    turn1_keys = []
    turn2_keys = []
    for sess_idx in range(41):
        user_turn = [user_marker] + [1000 + sess_idx * 100 + j for j in range(60)] + [end_marker]
        asst_and_turn2 = [200_003] + [5000 + j for j in range(300)] + [end_marker, user_marker, 999, end_marker]
        k1 = derive_session_lineage_key(
            "default",
            prompt_tokens=sys_prefix + user_turn,
            user_turn_token_id=user_marker,
            end_message_token_id=end_marker,
        )
        k2 = derive_session_lineage_key(
            "default",
            prompt_tokens=sys_prefix + user_turn + asst_and_turn2,
            user_turn_token_id=user_marker,
            end_message_token_id=end_marker,
        )
        assert k1 == k2  # Multi-turn stability across Turn 1 and Turn 2!
        turn1_keys.append(k1)
        turn2_keys.append(k2)

    assert len(set(turn1_keys)) == 41

    # Also verify system_prefix_tokens offset and body["messages"] divergence window.
    body_keys = set()
    for sess_idx in range(41):
        body = {
            "messages": [
                {"role": "system", "content": "X" * 6378},
                {"role": "user", "content": f"Session #{sess_idx} task description"},
                {"role": "assistant", "content": "working on it"},
                {"role": "user", "content": "follow-up turn"},
            ]
        }
        tenant, tier, lineage = classify_qos_and_lineage({}, body)
        assert (tenant, tier) == ("default", "standard")
        body_keys.add(lineage)
    assert len(body_keys) == 41

    # Explicit header hints (`x-session-id`, `prompt_cache_key`, `conversation_id`) take priority.
    h1 = derive_session_lineage_key("default", headers={"X-Session-ID": "claude-41"})
    h2 = derive_session_lineage_key("default", body={"prompt_cache_key": "claude-41"})
    h3 = derive_session_lineage_key("default", body={"conversation_id": "claude-41"})
    assert h1 == h2 == h3


def test_lineage_resolver_lru_is_strictly_bounded_and_deterministic_after_eviction():
    resolver = SessionLineageResolverV3(max_entries=16)
    first_key = resolver.derive_key("default", session_hint="session-0")
    for idx in range(1, 200):
        resolver.derive_key("default", session_hint=f"session-{idx}")
    st = resolver.stats()
    assert st["size"] == 16
    assert st["evictions"] == 184
    # Re-deriving evicted entry yields identical deterministic key.
    assert resolver.derive_key("default", session_hint="session-0") == first_key


# ---------------------------------------------------------------------------
# 2. Autellix Fair Scheduling Under 100% "default" Tenant Collapse
# ---------------------------------------------------------------------------
def test_shaper_interactive_session_jumps_ahead_of_5_agent_swarm_under_default_tenant():
    clock = _Clock(10.0)
    shaper = TenantQoSShaperV3(clock=clock, max_tracked_lineages=64)

    # 5 swarm agents under tenant="default", tier="standard" each emitted 12,146 tokens.
    swarm_keys = [derive_session_lineage_key("default", session_hint=f"swarm-{i}") for i in range(5)]
    for key in swarm_keys:
        shaper.on_tokens_served(
            "default", "standard", decode_tokens=12_146, session_lineage_id=key
        )

    # All 5 swarm agents enqueue their next turn BEFORE Marcos's interactive foreground session.
    for i, key in enumerate(swarm_keys):
        shaper.enqueue(f"swarm-req-{i}", "default", "standard", prompt_tokens=2048, session_lineage_id=key)

    marcos_key = derive_session_lineage_key("default", session_hint="marcos-foreground")
    shaper.on_tokens_served("default", "standard", decode_tokens=64, session_lineage_id=marcos_key)
    shaper.enqueue("marcos-req", "default", "standard", prompt_tokens=2048, session_lineage_id=marcos_key)

    first = shaper.pop_next_runnable(**OPEN)
    assert first is not None
    assert first.request_id == "marcos-req"
    assert first.tenant_id == "default"
    assert first.session_lineage_id == marcos_key

    # Jain's fairness reflects real imbalance across default's lineages (no longer artificially 1.0!).
    snap = shaper.stats()
    assert snap["tracked_lineages"] == 6
    assert snap["lineage_jains_fairness_index"] < 0.95
    assert snap["active_by_tenant"] == {"default": 1}


def test_shaper_tenant_quota_isolation_cannot_be_bypassed_by_creating_many_session_lineages():
    shaper = TenantQoSShaperV3(max_queued_per_tenant=4, max_active_per_standard_tenant=3)
    # Trying to bypass tenant="default" caps by minting distinct session IDs MUST still hit tenant cap!
    for i in range(3):
        shaper.on_request_started(f"act-{i}", "default", "standard", session_hint=f"s-{i}")
    blocked = shaper.check_arrival(
        "default", "standard", prompt_tokens=128, session_hint="brand-new-session", **OPEN
    )
    assert blocked.admit_to_queue and not blocked.can_start_immediately
    assert blocked.reason == "tenant_concurrency_cap"

    for i in range(4):
        shaper.enqueue(f"q-{i}", "default", "standard", prompt_tokens=128, session_hint=f"qs-{i}")
    overflow = shaper.check_arrival(
        "default", "standard", prompt_tokens=128, session_hint="qs-overflow", **OPEN
    )
    assert not overflow.admit_to_queue and overflow.reason == "tenant_queue_overflow"

    # A different verified tenant is completely unaffected.
    other = shaper.check_arrival("other-tenant", "standard", prompt_tokens=128, session_hint="qs-0", **OPEN)
    assert other.admit_to_queue and other.can_start_immediately


def test_admission_queue_autellix_lineage_fairness_and_starvation_freedom():
    clock = _Clock(100.0)
    queue = StarvationFreeQoSAdmissionQueueV3(clock=clock, max_tracked_lineages=64)

    # 5 swarm sessions under tenant="default" burn 12,146 decode tokens each.
    swarm_keys = [derive_session_lineage_key("default", session_hint=f"swarm-{i}") for i in range(5)]
    for i, key in enumerate(swarm_keys):
        queue.record_service("default", decode_tokens=12_146, session_lineage_id=key)
        queue.enqueue(
            f"swarm-{i}", "default", qos_tier="standard", uncached_tokens=1024, session_lineage_id=key
        )

    # Marcos's foreground session (same tenant="default", same tier="standard") arrives later with low service.
    marcos_key = derive_session_lineage_key("default", session_hint="marcos-chat")
    queue.enqueue(
        "marcos-turn", "default", qos_tier="standard", uncached_tokens=2048, session_lineage_id=marcos_key
    )

    lstats = queue.lineage_stats()
    assert lstats["active_tenants"] == 1
    assert lstats["active_lineages"] == 6

    first = queue.pop_next()
    assert first is not None
    assert first.ticket.request_id == "marcos-turn"
    assert not first.starvation_escalated

    # Starvation-freedom: after 15s wait, a waiting swarm ticket still escalates over fresh arrivals.
    clock.now += 15.0
    queue.enqueue(
        "marcos-turn-2", "default", qos_tier="standard", uncached_tokens=256, session_lineage_id=marcos_key
    )
    escalated = queue.pop_next()
    assert escalated is not None
    assert escalated.ticket.request_id == "swarm-0"
    assert escalated.starvation_escalated is True

    # Cross-tenant isolation: heavy service on tenant-a/sess-x NEVER penalizes tenant-b/sess-x.
    queue2 = StarvationFreeQoSAdmissionQueueV3(clock=clock)
    queue2.record_service("tenant-a", decode_tokens=20_000, session_hint="shared-name")
    queue2.enqueue("req-a", "tenant-a", qos_tier="standard", uncached_tokens=512, session_hint="shared-name")
    queue2.enqueue("req-b", "tenant-b", qos_tier="standard", uncached_tokens=512, session_hint="shared-name")
    assert queue2.pop_next().ticket.request_id == "req-b"


# ---------------------------------------------------------------------------
# 3. Strict max_tokens Ceiling & Non-Stream Classifier Reasoning Cap
# ---------------------------------------------------------------------------
def test_non_stream_helper_call_never_inflates_above_client_max_tokens_and_caps_thinking():
    # Live splice incident: non-streaming helper call max_tokens=2112, tool_count=5, sys_len=6378, compact=False.
    alloc = resolve_effective_token_budget(
        client_max_tokens=2112,
        requested_max_tokens=4096,  # Attempted inflation MUST be clamped!
        stream=False,
        requested_thinking_budget=4096,  # Huge thinking request MUST NOT inflate ceiling!
        tool_count=5,
        system_prompt_chars=6378,
        compact=False,
    )
    assert alloc.effective_max_tokens == 2112
    assert alloc.clamped_from_requested_max is True
    assert alloc.effective_thinking_cap <= 512
    assert alloc.reserved_answer_headroom >= 1600
    assert alloc.effective_thinking_cap + alloc.reserved_answer_headroom == 2112

    policy = ReasoningBudgetPolicyV3.for_request(
        client_max_tokens=2112,
        stream=False,
        requested_thinking_budget=4096,
        tool_count=5,
        system_prompt_chars=6378,
        compact=False,
    )
    assert policy.effective_max_tokens() == 2112
    assert policy.effective_thinking_cap() <= 512

    gov = TokenBudgetReasoningGovernorV3(
        policy,
        thinking_start_token_id=THINK,
        end_message_token_id=END,
        next_block_prefix_token_ids=(MODEL, TOOL),
    )
    # Start thinking and stream 1000 non-repeating tokens in speculative chunks of 8.
    closed_at = None
    stopped_at = None
    tok = 100
    step = gov.observe_tokens([THINK])
    assert step.action == "continue"

    for _ in range(500):
        chunk = [tok + j for j in range(8)]
        tok += 8
        step = gov.observe_tokens(chunk)
        if step.action == "close_thinking_now":
            closed_at = step.thinking_tokens_used
            # Inject transition tokens so the model switches to tool call/answer.
            step = gov.observe_tokens(step.forced_transition_tokens)
        if step.action == "stop_max_tokens_reached":
            stopped_at = step.total_tokens_used
            break

    assert closed_at is not None and closed_at <= 512 + 8
    assert stopped_at == 2112
    assert gov.total_tokens_used == 2112
    assert gov.should_stop is True
    assert gov.trim_tokens_to_budget([1, 2, 3, 4]) == ()
    assert gov.clamp_reported_usage(3560) == 2112
    assert gov.stats()["total_tokens_used"] == 2112
    assert gov.stats()["max_tokens_stops"] >= 1


@pytest.mark.parametrize("small_max", [64, 128, 256])
def test_non_stream_small_classifier_caps_thinking_to_zero_and_enforces_exact_ceiling(small_max):
    policy = ReasoningBudgetPolicyV3.for_request(client_max_tokens=small_max, stream=False)
    assert policy.effective_max_tokens() == small_max
    assert policy.effective_thinking_cap() == 0

    gov = TokenBudgetReasoningGovernorV3(
        policy,
        thinking_start_token_id=THINK,
        end_message_token_id=END,
        next_block_prefix_token_ids=(MODEL, TEXT),
    )
    # Immediately forces thinking closed on entry so the classifier outputs its label directly.
    d0 = gov.observe_tokens([THINK])
    assert d0.action == "close_thinking_now"
    assert d0.forced_transition_tokens == (END, MODEL, TEXT)
    gov.observe_tokens(d0.forced_transition_tokens)

    # Speculative chunk clipping prevents overrunning client_max_tokens.
    while not gov.should_stop:
        raw_chunk = list(range(10_000 + gov.total_tokens_used, 10_008 + gov.total_tokens_used))
        clipped = gov.trim_tokens_to_budget(raw_chunk)
        assert len(clipped) <= gov.remaining_tokens
        res = gov.observe_tokens(clipped)
        if gov.should_stop:
            assert res.action == "stop_max_tokens_reached"
    assert gov.total_tokens_used == small_max


def test_streaming_policy_also_never_exceeds_client_max_tokens_and_respects_effort_none():
    p_none = ReasoningBudgetPolicyV3.for_request(
        client_max_tokens=4096, stream=True, reasoning_effort="none"
    )
    assert p_none.effective_max_tokens() == 4096
    assert p_none.effective_thinking_cap() == 0

    p_clamped = ReasoningBudgetPolicyV3(max_tokens=8192, client_max_tokens=1000)
    assert p_clamped.effective_max_tokens() == 1000
    assert p_clamped.effective_thinking_cap() == 488  # min(750, 1000 - 512)


# ---------------------------------------------------------------------------
# 4. Closed-Loop SLO & Memory Governor Self-Ticking, Hysteresis & Overhead
# ---------------------------------------------------------------------------
def test_memory_governor_evaluate_if_due_rate_limiting_and_metrics_auto_tick():
    clock = _Clock(10.0)
    samples = [
        MemoryTelemetrySample(30, 100, 0, 1000, 0, 1000),  # normal
        MemoryTelemetrySample(88, 100, 0, 1000, 0, 1000),  # high
        MemoryTelemetrySample(95, 100, 0, 1000, 0, 1000),  # critical
        MemoryTelemetrySample(90, 100, 0, 1000, 0, 1000),  # still critical (exit < 0.89)
        MemoryTelemetrySample(88, 100, 0, 1000, 0, 1000),  # drops to high
    ]
    idx = [0]

    def provider():
        cur = samples[min(idx[0], len(samples) - 1)]
        idx[0] += 1
        return cur

    gov = UnifiedMemoryPressureGovernorV3(clock=clock, min_eval_interval_s=1.0, sample_provider=provider)
    # First /metrics poll ticks automatically!
    st0 = gov.stats()
    assert st0["evaluations"] == 1
    assert st0["current_state"] == "normal"

    # Rapid polls within 1.0s are rate-limited (no extra evaluations).
    clock.now = 10.5
    assert gov.stats()["evaluations"] == 1
    clock.now = 10.99
    assert gov.evaluate_if_due().state == "normal"
    assert gov.stats()["evaluations"] == 1

    # At >= 1.0s, advances through high -> critical -> hysteresis hold -> high.
    clock.now = 11.0
    assert gov.stats()["current_state"] == "high"
    assert gov.stats()["evaluations"] == 2

    clock.now = 12.0
    assert gov.evaluate_if_due().state == "critical"
    clock.now = 13.0
    assert gov.evaluate_if_due().state == "critical"  # hysteresis hold at 0.90 >= 0.89
    clock.now = 14.0
    assert gov.evaluate_if_due().state == "high"
    assert gov.stats()["evaluations"] == 5


def test_closed_loop_governor_maybe_tick_regimes_hysteresis_and_memory_provider():
    clock = _Clock(100.0)
    mem_sample_box = [MemoryTelemetrySample(30, 100, 0, 1000, 0, 1000)]
    mem_gov = UnifiedMemoryPressureGovernorV3(
        base_max_batch_size=16,
        min_batch_size=2,
        clock=clock,
        min_eval_interval_s=1.0,
        sample_provider=lambda: mem_sample_box[0],
    )
    tick_box = [ControlTickInputsV3(active_decode_count=2, pending_prefill_count=0, recent_max_itl_ms=50.0)]
    gov = ClosedLoopServingGovernorV3(
        memory_governor=mem_gov,
        base_max_batch_size=16,
        itl_slo_ms=250.0,
        min_tick_interval_s=1.0,
        clock=clock,
        inputs_provider=lambda: tick_box[0],
    )

    # First /metrics poll auto-ticks steady regime.
    st = gov.stats()
    assert st["ticks_total"] == 1
    assert st["current_regime"] == "steady"

    # Rate-limited inside 1.0s window.
    clock.now = 100.4
    tick_box[0] = ControlTickInputsV3(2, 4, 220.0)
    assert gov.maybe_tick().regime == "steady"
    assert gov.stats()["ticks_total"] == 1

    # At t=101.0 -> enters itl_protective (220 > 200).
    clock.now = 101.0
    assert gov.maybe_tick().regime == "itl_protective"

    # ITL hysteresis holds itl_protective inside [175, 200] deadband (no chatter!).
    clock.now = 102.0
    tick_box[0] = ControlTickInputsV3(2, 4, 185.0)
    assert gov.maybe_tick().regime == "itl_protective"

    # Drops cleanly below exit threshold (< 175) into prefill_catchup!
    clock.now = 103.0
    tick_box[0] = ControlTickInputsV3(2, 4, 150.0)
    assert gov.maybe_tick().regime == "prefill_catchup"

    # Attached memory provider drives memory_constrained & memory_emergency even with memory_sample=None!
    clock.now = 104.0
    mem_sample_box[0] = MemoryTelemetrySample(88, 100, 0, 1000, 0, 1000)
    assert gov.maybe_tick().regime == "memory_constrained"

    clock.now = 105.0
    mem_sample_box[0] = MemoryTelemetrySample(96, 100, 0, 1000, 0, 1000)
    plan_emerg = gov.maybe_tick()
    assert plan_emerg.regime == "memory_emergency"
    assert plan_emerg.max_batch_size_cap == 2
    assert gov.stats()["ticks_total"] == 6
    assert mem_gov.stats()["evaluations"] == 6


def test_self_ticking_governors_have_zero_lock_contention_and_sub_50us_fast_path():
    # Verify non-blocking concurrency: a slow provider NEVER blocks sibling callers.
    entered = threading.Event()
    release = threading.Event()

    def slow_mem_provider():
        entered.set()
        release.wait(timeout=5.0)
        return MemoryTelemetrySample(90, 100, 0, 1000, 0, 1000)

    mem_gov = UnifiedMemoryPressureGovernorV3(min_eval_interval_s=1.0)
    initial = mem_gov.evaluate_if_due(MemoryTelemetrySample(20, 100, 0, 1000, 0, 1000), now=0.0)
    assert initial.state == "normal"

    def slow_slo_provider():
        entered.set()
        release.wait(timeout=5.0)
        return ControlTickInputsV3(2, 3, 220.0)

    slo_gov = ClosedLoopServingGovernorV3(min_tick_interval_s=1.0)
    slo_init = slo_gov.maybe_tick(ControlTickInputsV3(1, 0, 30.0), now=0.0)
    assert slo_init.regime == "steady"

    for gov, slow_fn, expected_cached in (
        (mem_gov, slow_mem_provider, initial),
        (slo_gov, slow_slo_provider, slo_init),
    ):
        entered.clear()
        release.clear()
        with ThreadPoolExecutor(max_workers=4) as pool:
            leader = pool.submit(gov.maybe_tick, slow_fn, now=5.0)
            assert entered.wait(timeout=2.0)
            t0 = time.perf_counter()
            concurrent = [
                pool.submit(gov.maybe_tick, slow_fn, now=5.0).result(timeout=1.0)
                for _ in range(3)
            ]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert all(res == expected_cached for res in concurrent)
            assert elapsed_ms < 250.0  # Never blocked waiting for the leader's slow provider!
            release.set()
            updated = leader.result(timeout=2.0)
            assert updated != expected_cached

    # Latency check: 2,000 rate-limited fast-path calls stay well under 50 us/call (typically < 2 us).
    clock = _Clock(100.0)
    fast_mem = UnifiedMemoryPressureGovernorV3(clock=clock, min_eval_interval_s=1.0)
    fast_slo = ClosedLoopServingGovernorV3(clock=clock, min_tick_interval_s=1.0)
    sample = MemoryTelemetrySample(40, 100, 0, 1000, 0, 1000)
    tick = ControlTickInputsV3(4, 1, 45.0, memory_sample=sample)
    fast_mem.evaluate_if_due(sample)
    fast_slo.maybe_tick(tick)

    t0 = time.perf_counter()
    for _ in range(2000):
        fast_mem.evaluate_if_due(sample)
        fast_slo.maybe_tick(tick)
    us_per_pair = (time.perf_counter() - t0) * 1e6 / 2000.0
    assert us_per_pair < 50.0


# ---------------------------------------------------------------------------
# 5. Cython 3.x Directive & Compilation Verification Across All 5 Owned Files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "module",
    [shaper_mod, queue_mod, budget_mod, autotune_mod, mem_mod],
    ids=[
        "tenant_qos_shaper",
        "qos_aging_admission_queue",
        "token_budget_reasoning_governor",
        "live_slo_autotune_loop",
        "memory_pressure_governor",
    ],
)
def test_all_l3_serving_modules_preserve_cython_directive_and_compile_cleanly(module, tmp_path):
    src = Path(module.__file__)
    first_line = src.read_text(encoding="utf-8").splitlines()[0].strip()
    assert first_line == "# cython: annotation_typing=False"

    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    staged = tmp_path / src.name
    shutil.copyfile(src, staged)
    cythonize(
        [Extension(f"_l3_check_{src.stem}", [str(staged)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    c_file = staged.with_suffix(".c")
    assert c_file.stat().st_size > 0
    with c_file.open(encoding="utf-8", errors="replace") as handle:
        assert f"Generated by Cython {cython.__version__}" in handle.readline()
