# cython: annotation_typing=False
"""Verify Wave 25 tool policy, quota headers and prefix routing on CPU."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from operator import index
from time import perf_counter
from typing import Any

from .prefix_cache_hot_key_replication_advisor import (
    HotPrefixReplicationPlanV3,
    PrefixWarmHintV3,
    SelectivePrefixReplicationControllerV3,
)
from .tenant_rate_limit_headers_and_token_bucket import (
    MultiDimensionalRateLimiterV3,
    RateLimitDecisionV3,
    TenantRateLimitQuotaV3,
)
from .tool_choice_and_parallel_calls_governor import (
    NormalizedToolChoicePlanV3,
    PostprocessedToolTurnV3,
    ToolChoiceAndParallelGovernorV3,
    ToolChoiceConstraintError,
)
from .waves_24_e2e_harness import Waves24RuntimeHarnessV3


@dataclass(frozen=True)
class Wave25PhaseResult:
    phase: str
    passed: bool
    duration_ms: float
    metrics: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class Waves25VerificationReportV3:
    passed: bool
    seed: int
    total_duration_ms: float
    phases: tuple[Wave25PhaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a detached report in JSON-native containers."""
        return _json_native(asdict(self))


def _json_native(value):
    if isinstance(value, dict):
        return {key: _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


def _tool_choice_error(governor, plan, calls, reason):
    try:
        governor.postprocess_assistant_output(plan, text="", tool_calls=calls, strict=True)
    except ToolChoiceConstraintError as exc:
        _require(str(exc) == reason, f"strict tool policy produced the wrong error: {exc}")
        return
    raise AssertionError(f"strict tool policy did not reject {reason}")


def _cross_protocol_tool_choice_and_parallel_clamping(seed: int) -> dict[str, Any]:
    governor = ToolChoiceAndParallelGovernorV3()
    tool, other = f"lookup_{seed % 17}", "write_note"
    schema = {"type": "object", "properties": {"key": {"type": "string"}},
              "required": ["key"], "additionalProperties": False}
    chat_tools = [{"type": "function", "function": {"name": name, "parameters": schema, "strict": True}}
                  for name in (other, tool)]
    response_tools = [{"type": "function", "name": name, "parameters": schema, "strict": True}
                      for name in (other, tool)]
    anthropic_tools = [{"name": name, "input_schema": schema, "strict": True} for name in (other, tool)]

    def chat_call(name, label):
        return {"id": f"call_{label}", "type": "function",
                "function": {"name": name, "arguments": '{"key":"fixture"}'}}

    def response_call(name, label):
        return {"call_id": f"call_{label}", "type": "function_call",
                "name": name, "arguments": '{"key":"fixture"}'}

    def anthropic_call(name, label):
        return {"id": f"call_{label}", "type": "tool_use", "name": name, "input": {"key": "fixture"}}

    protocols = (
        (
            "openai_chat",
            governor.resolve_openai_chat(chat_tools, "none"),
            governor.resolve_openai_chat(chat_tools, "required"),
            governor.resolve_openai_chat(chat_tools, {"type": "function", "function": {"name": tool}},
                                         parallel_tool_calls=False),
            chat_call,
        ),
        (
            "openai_responses",
            governor.resolve_openai_responses(response_tools, "none"),
            governor.resolve_openai_responses(response_tools, "required"),
            governor.resolve_openai_responses(response_tools, {"type": "function", "name": tool},
                                              parallel_tool_calls=False),
            response_call,
        ),
        (
            "anthropic_messages",
            governor.resolve_anthropic_messages(anthropic_tools, {"type": "none"}),
            governor.resolve_anthropic_messages(anthropic_tools, {"type": "any"}),
            governor.resolve_anthropic_messages(
                anthropic_tools, {"type": "tool", "name": tool, "disable_parallel_tool_use": True},
            ),
            anthropic_call,
        ),
    )
    stripped = required_ok = named_ok = clamped = 0
    for protocol, none, required, named, build_call in protocols:
        first, second = build_call(tool, "first"), build_call(tool, "second")
        wrong = build_call(other, "other")
        none_out = governor.postprocess_assistant_output(none, text="visible", tool_calls=(first,))
        _require(isinstance(none, NormalizedToolChoicePlanV3) and none.mode == "none"
                 and not none.effective_tools and none.jump_forward_prefix_text is None
                 and isinstance(none_out, PostprocessedToolTurnV3) and none_out.text == "visible"
                 and none_out.tool_calls == () and none_out.stripped_forbidden_count == 1,
                 f"{protocol} none did not remove definitions and suppress emitted calls")
        _tool_choice_error(governor, none, (first,), "tool_calls_forbidden")
        stripped += none_out.stripped_forbidden_count

        absent = governor.postprocess_assistant_output(
            required, text="visible", tool_calls=(build_call("undeclared", "invalid"),),
        )
        allowed = governor.postprocess_assistant_output(required, text="", tool_calls=(wrong,), strict=True)
        _require(required.mode == "required" and len(required.effective_tools) == 2
                 and not absent.constraint_satisfied and not absent.tool_calls
                 and absent.violation_reason == "required_tool_call_missing"
                 and allowed.constraint_satisfied and allowed.tool_calls == (wrong,),
                 f"{protocol} required/any did not enforce at least one declared tool")
        _tool_choice_error(governor, required, (), "required_tool_call_missing")
        required_ok += 1

        _require(named.mode == "named" and named.forced_tool_name == tool and not named.allow_parallel_calls
                 and named.stop_after_first_tool_call and named.effective_tools == (chat_tools[1],)
                 and named.jump_forward_prefix_text
                 == '<tool_call>\n{"name": ' + json.dumps(tool) + ', "arguments": ',
                 f"{protocol} named choice lost its single-tool schema or jump-forward hint")
        outcome = governor.postprocess_assistant_output(named, text="visible", tool_calls=(wrong, first, second))
        _require(outcome.constraint_satisfied and outcome.text == "visible"
                 and outcome.tool_calls == (first,) and outcome.stripped_forbidden_count == 1
                 and outcome.clamped_parallel_count == 2,
                 f"{protocol} serial selection did not keep exactly the first valid call")
        _tool_choice_error(governor, named, (wrong,), "wrong_tool_called")
        named_ok += 1
        clamped += outcome.clamped_parallel_count

    return {"protocols_verified": tuple(entry[0] for entry in protocols), "none_stripped_calls": stripped,
            "required_protocols_enforced": required_ok, "named_single_tool_plans": named_ok,
            "clamped_parallel_calls": clamped}


def _balances(decision: RateLimitDecisionV3) -> tuple[int, int, int]:
    return decision.remaining_requests, decision.remaining_input_tokens, decision.remaining_output_tokens


def _cache_aware_rate_limiter_and_sdk_headers(seed: int) -> dict[str, Any]:
    clock = _Clock()
    quota = TenantRateLimitQuotaV3(rpm=4, itpm=120, otpm=60)
    limiter = MultiDimensionalRateLimiterV3(
        default_quotas={"interactive": quota}, clock=clock, wall_clock=lambda: 1_700_000_000,
    )
    tenant = f"fixture-{seed}"

    def reserve(*, cold=0, cached=0, output=0, tenant_id=tenant):
        return limiter.check_and_reserve(tenant_id, uncached_input_tokens=cold,
                                         cached_input_tokens=cached, reserved_output_tokens=output)

    accepted = reserve(cold=30, cached=200, output=40)
    _require(isinstance(accepted, RateLimitDecisionV3) and accepted.allowed and accepted.reservation_id is not None
             and accepted.charged_input_tokens == 50 and accepted.reserved_output_tokens == 40
             and _balances(accepted) == (3, 70, 20), "cached input was not charged at 0.1x across the atomic reservation")
    oai = limiter.format_openai_headers(accepted)
    anth = limiter.format_anthropic_headers(accepted)
    _require(oai == {
        "x-ratelimit-limit-requests": "4", "x-ratelimit-limit-tokens": "180",
        "x-ratelimit-remaining-requests": "3", "x-ratelimit-remaining-tokens": "90",
        "x-ratelimit-reset-requests": "15s", "x-ratelimit-reset-tokens": "40s",
    }, "OpenAI headers did not report the correct remaining tokens and reset durations")
    _require(anth["anthropic-ratelimit-input-tokens-remaining"] == "70"
             and anth["anthropic-ratelimit-output-tokens-remaining"] == "20"
             and anth["anthropic-ratelimit-tokens-limit"] == "180"
             and anth["anthropic-ratelimit-requests-reset"] == "2023-11-14T22:13:35Z"
             and anth["anthropic-ratelimit-input-tokens-reset"] == "2023-11-14T22:13:45Z"
             and anth["anthropic-ratelimit-tokens-reset"] == "2023-11-14T22:14:00Z"
             and "retry-after" not in anth, "Anthropic headers did not report per-dimension budgets or UTC resets")

    output_denial = reserve(cold=20, output=45)
    input_denial = reserve(cold=90)
    rpm_tenant = f"{tenant}-rpm"
    limiter.set_tenant_quota(rpm_tenant, TenantRateLimitQuotaV3(rpm=1, itpm=120, otpm=60))
    _require(reserve(tenant_id=rpm_tenant).allowed, "fresh request bucket was empty")
    request_denial = reserve(cold=2, output=3, tenant_id=rpm_tenant)
    denied = (output_denial, input_denial, request_denial)
    dimensions = tuple(item.limiting_dimension for item in denied)
    _require(all(not item.allowed and item.reservation_id is None for item in denied)
             and dimensions == ("output_tokens", "input_tokens", "requests")
             and tuple(item.retry_after_s for item in denied) == (25, 10, 60)
             and _balances(output_denial) == _balances(input_denial) == _balances(accepted)
             and _balances(request_denial) == (0, 120, 60),
             "a single exhausted dimension partially spent another bucket or gave the wrong retry delay")
    oai_retry = limiter.format_openai_headers(output_denial)["Retry-After"]
    anth_retry = limiter.format_anthropic_headers(output_denial)["retry-after"]
    _require(oai_retry == anth_retry == "25", "OpenAI or Anthropic rejection missed Retry-After")

    _require(limiter.reconcile_completion(accepted.reservation_id, actual_output_tokens=15)
             and not limiter.reconcile_completion(accepted.reservation_id, actual_output_tokens=0),
             "output credit was not refunded exactly once")
    observed = reserve()
    refund = observed.remaining_output_tokens - accepted.remaining_output_tokens
    _require(observed.allowed and refund == 25 and limiter.reconcile_completion(
        observed.reservation_id, actual_output_tokens=1_000
    ), "refund did not reach the output bucket or overage reconciliation failed")
    debt = reserve(output=1)
    _require(not debt.allowed and debt.limiting_dimension == "output_tokens" and debt.remaining_output_tokens == 0
             and debt.reset_output_tokens_s == 120 and debt.retry_after_s == 61,
             "overage debt was not capped to one output bucket")
    clock.now = 60
    after_minute = reserve(output=1)
    _require(not after_minute.allowed and after_minute.retry_after_s == 1,
             "capped output debt refilled before the true retry deadline")
    clock.now = 61
    _require(reserve(output=1).allowed and limiter.stats()["reconciled"] == 2,
             "a refilled output bucket did not resume admission")
    return {"weighted_input_tokens": accepted.charged_input_tokens, "atomic_denial_dimensions": dimensions,
            "output_tokens_refunded": refund, "bounded_output_debt_tokens": int(debt.reset_output_tokens_s) - quota.otpm,
            "openai_retry_after": oai_retry, "anthropic_retry_after": anth_retry}


def _hot_prefix_hrw_selective_replication(seed: int) -> dict[str, Any]:
    clock = _Clock()
    controller = SelectivePrefixReplicationControllerV3(
        per_replica_hot_concurrency=2, max_replication_factor=3, scale_down_ratio=0.6,
        scale_down_cooldown_s=10, clock=clock,
    )
    roster = ("anchor-0", "spot-1", "spot-2", "anchor-3")
    prefix = f"fixture-prefix-{seed}"
    leases = []

    def acquire(roster_snapshot=roster, **kwargs):
        plan, lease = controller.acquire_route(prefix, roster_snapshot, **kwargs)
        _require(isinstance(plan, HotPrefixReplicationPlanV3), "replication advisor did not return a route plan")
        leases.append(lease)
        return plan

    def release_to(active):
        while len(leases) > active:
            _require(controller.release_route(leases.pop()), "replication lost a live route lease")

    grown = [acquire(roster if sample % 2 == 0 else roster[::-1]) for sample in range(5)]
    factors = tuple(plan.replication_factor for plan in grown)
    rank = grown[-1].target_replicas
    _require(factors == (1, 1, 2, 2, 3) and len(set(rank)) == 3
             and all(plan.target_replicas == rank[:plan.replication_factor]
                     and plan.selected_replica in plan.target_replicas
                     for plan in grown)
             and {plan.selected_replica for plan in grown} == set(rank)
             and grown[2].reason == grown[4].reason == "scaled_up",
             "HRW rank moved existing targets while growing or failed to balance across top-K")
    hints = controller.drain_warm_hints()
    _require(hints == [PrefixWarmHintV3(grown[-1].prefix_key, (rank[1],), 2),
                      PrefixWarmHintV3(grown[-1].prefix_key, (rank[2],), 3)]
             and not controller.drain_warm_hints(), "warm hints did not name only newly added replicas")
    outsider, = set(roster) - set(rank)
    warm = acquire(replica_inflight={rank[0]: 0, rank[1]: 1, rank[2]: 1, outsider: 0},
                   warm_replicas={rank[2], outsider})
    balanced = acquire(replica_inflight={rank[0]: 1, rank[1]: 0, rank[2]: 2, outsider: 0},
                       warm_replicas={rank[2], outsider})
    _require(warm.target_replicas == balanced.target_replicas == rank
             and warm.selected_replica == rank[2] and balanced.selected_replica == rank[1],
             "routing did not prefer an unsaturated warm replica then least load inside top-K")

    release_to(2)
    clock.now = 9.75
    too_soon = acquire()
    clock.now = 10
    still_busy = acquire()  # Three already active: above the 2.4 scale-down threshold for K=3.
    release_to(2)
    down_two = acquire()
    release_to(1)
    clock.now = 19.75
    second_cooldown = acquire()
    release_to(1)
    clock.now = 20
    down_one = acquire()
    shrunk = tuple(plan.replication_factor for plan in (too_soon, still_busy, down_two, second_cooldown, down_one))
    _require(shrunk == (3, 3, 2, 2, 1)
             and down_two.reason == down_one.reason == "scaled_down"
             and down_two.target_replicas == rank[:2] and down_one.target_replicas == rank[:1]
             and not controller.drain_warm_hints(),
             "scale-down ignored cooldown or its load threshold, moved HRW rank, or emitted warm hints")
    release_to(0)
    stats = controller.stats()
    _require(stats["scale_ups"] == stats["scale_downs"] == 2 and not stats["active_leases"],
             "replication counters or final lease inventory were wrong")
    return {"scale_up_factors": factors, "warm_hint_factors": tuple(hint.replication_factor for hint in hints),
            "warm_selected_rank": rank.index(warm.selected_replica) + 1,
            "least_loaded_selected_rank": rank.index(balanced.selected_replica) + 1,
            "scale_down_factors": shrunk, "remaining_active_leases": stats["active_leases"]}


def _wave_24_regression_continuity(seed: int) -> dict[str, Any]:
    report = Waves24RuntimeHarnessV3.run_all(seed=seed)
    failed = tuple(f"{phase.phase}: {phase.error}" for phase in report.phases if not phase.passed)
    _require(report.all_passed and report.seed == seed and len(report.phases) == 4 and not failed,
             "Wave 24 regression: " + ("; ".join(failed) or "wrong seed, phase count or verdict"))
    return {"wave24_seed": report.seed, "wave24_phases_passed": sum(phase.passed for phase in report.phases),
            "wave24_phase_names": tuple(phase.phase for phase in report.phases)}


class Waves25RuntimeHarnessV3:
    """Run all four in-process scenarios; failures remain phase-local."""

    @staticmethod
    def run_all_phases(*, seed: int = 20261201) -> Waves25VerificationReportV3:
        seed = index(seed)
        started = perf_counter()
        phases = []
        for phase, verify in (
            ("cross_protocol_tool_choice_and_parallel_clamping", _cross_protocol_tool_choice_and_parallel_clamping),
            ("cache_aware_rate_limiter_and_sdk_headers", _cache_aware_rate_limiter_and_sdk_headers),
            ("hot_prefix_hrw_selective_replication", _hot_prefix_hrw_selective_replication),
            ("wave_24_regression_continuity", _wave_24_regression_continuity),
        ):
            phase_started = perf_counter()
            try:
                metrics = verify(seed)
            except Exception as exc:
                phases.append(Wave25PhaseResult(
                    phase, False, (perf_counter() - phase_started) * 1000, {}, f"{type(exc).__name__}: {exc}",
                ))
            else:
                phases.append(Wave25PhaseResult(phase, True, (perf_counter() - phase_started) * 1000, metrics))
        return Waves25VerificationReportV3(
            all(phase.passed for phase in phases), seed, (perf_counter() - started) * 1000, tuple(phases),
        )


def format_wave_25_markdown(report: Waves25VerificationReportV3) -> str:
    """Render CPU timing and evidence for each phase."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Wave 25 CPU verification", "",
        f"**{status}** · seed {report.seed} · {report.total_duration_ms:.2f} ms", "",
        "| Phase | Result | Duration (ms) | Evidence |", "| --- | --- | ---: | --- |",
    ]
    for phase in report.phases:
        evidence = phase.error or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        evidence = " ".join(evidence.splitlines()).replace("|", r"\|")
        name = " ".join(phase.phase.splitlines()).replace("|", r"\|")
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {name} | {verdict} | {phase.duration_ms:.2f} | {evidence} |")
    return "\n".join(lines) + "\n"
