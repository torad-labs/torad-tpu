"""Seeded CPU microbenchmarks for the serving control plane.

The radix dependency imports JAX through session parking, but the workloads use
host state only: no device kernels, model weights, or network I/O. Invariants
are deterministic; wall-clock measurements are for comparing like-for-like runs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
from operator import index
from random import Random
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

from models.inkling2_small.serving.dspark_calibration_monitor import DSparkNetSpeedupGuardV3
from models.inkling2_small.serving.kv_fragmentation_defrag import (
    ContiguousRunKVAllocatorV3,
    IdleKVDefragPlannerV3,
    measure_page_table_contiguity,
)
from models.inkling2_small.serving.live_slo_autotune_loop import (
    ClosedLoopServingGovernorV3,
    ControlTickInputsV3,
)
from models.inkling2_small.serving.memory_pressure_governor import MemoryTelemetrySample
from models.inkling2_small.serving.moe_expert_load_tracker import EP4ExpertLoadAnalyzerV3
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot
from models.inkling2_small.serving.prefix_fleet_router import (
    BoundedLoadConsistentHashRingV3,
    ReplicaHealthSnapshot,
)
from models.inkling2_small.serving.radix_subpage_cache import RadixSubPagePrefixTreeV3
from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
from models.inkling2_small.serving.request_hedging_circuit_breaker import TailLatencyHedgerAndBreakerV3
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot
from models.inkling2_small.serving.spec_depth_autotuner import OnlineSpecDepthAutotunerV3
from models.inkling2_small.serving.structured_tool_grammar import ToolJumpForwardDrafterV3


@dataclass(frozen=True)
class SubsystemBenchmarkRow:
    subsystem: str
    passed: bool
    ops_per_sec: float
    p50_us: float
    p99_us: float
    key_metric_name: str
    key_metric_value: float
    detail: str = ""


@dataclass(frozen=True)
class FullStackScorecardV3:
    passed: bool
    rows: tuple[SubsystemBenchmarkRow, ...]
    total_elapsed_ms: float
    summary: dict[str, Any]


@dataclass
class _Measurements:
    outcomes: list[Any]
    durations_ns: list[int]

    def row(
        self, subsystem: str, passed: bool, metric: str, value: float, detail: str
    ) -> SubsystemBenchmarkRow:
        ordered = sorted(self.durations_ns)
        count = len(ordered)
        return SubsystemBenchmarkRow(
            subsystem, passed,
            1e9 * count / sum(ordered),
            median(ordered) / 1e3,
            ordered[(99 * count - 1) // 100] / 1e3,
            metric, value, detail,
        )


def _measure(workload: Callable[[Any], Any], cases: Iterable[Any]) -> _Measurements:
    outcomes = []
    durations = []
    for case in cases:
        start = perf_counter_ns()
        result = workload(case)
        durations.append(max(1, perf_counter_ns() - start))
        outcomes.append(result)
    return _Measurements(outcomes, durations)


def _clock() -> float:
    """Keep controller TTL/cooldown time independent of performance timing."""
    return 10.0


class _CharacterTokenizer:
    """Deterministic token boundary for exercising the real grammar drafter."""

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(map(ord, text))

    @staticmethod
    def decode(ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(map(chr, ids))


class FullStackBenchmarkSuiteV3:
    """Time small real workloads and gate each on its serving invariant."""

    def __init__(self, *, iterations: int = 64, seed: int = 42) -> None:
        self._iterations = index(iterations)
        if self._iterations < 1:
            raise ValueError("iterations must be positive")
        self._seed = index(seed)

    def run_scorecard(self) -> FullStackScorecardV3:
        """Run every row from fresh state, retaining other results on a row failure."""
        start = perf_counter_ns()
        rng = Random(self._seed)
        workloads = (
            ("radix_subpage_cow", self._radix),
            ("speculative_cascade", self._speculation),
            ("closed_loop_governor", self._governor),
            ("kv_allocator_defrag", self._defrag),
            ("moe_ep4_balancer", self._moe),
            ("fleet_routing_hedging", self._fleet),
        )
        rows = []
        for name, workload in workloads:
            try:
                rows.append(workload(name, Random(rng.getrandbits(64))))
            except Exception as exc:
                rows.append(SubsystemBenchmarkRow(
                    name, False, 0.0, 0.0, 0.0, "unavailable", 0.0,
                    f"{type(exc).__name__}: {exc}",
                ))
        passed_rows = sum(row.passed for row in rows)
        return FullStackScorecardV3(
            passed_rows == len(rows), tuple(rows), (perf_counter_ns() - start) / 1e6,
            {
                "seed": self._seed,
                "iterations": self._iterations,
                "subsystems_total": len(rows),
                "subsystems_passed": passed_rows,
            },
        )

    def _radix(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        trunk = tuple(rng.sample(range(100, 10_000), 11))
        queries = tuple(trunk + (i, 99) for i in range(4))
        tail_array = np.arange(4, dtype=np.uint8)
        tail_array.setflags(write=False)

        def snapshot(tokens):
            boundary = BoundarySnapshot(boundary_tokens=len(tokens))
            tail = SubPageTailSnapshot(
                tail_array, tail_array, None, None, tokens[8:], len(tokens), boundary
            )
            return boundary, tail

        long_boundary, long_tail = snapshot(queries[0][:-1])
        boundary, tail = snapshot(trunk)

        def workload(_):
            tree = RadixSubPagePrefixTreeV3(page_size=8, clock=_clock)
            tree.insert_branch_point(
                queries[0][:-1], boundary_snapshot=long_boundary, tail_snapshot=long_tail
            )
            tree.insert_branch_point(trunk, boundary_snapshot=boundary, tail_snapshot=tail)
            forks = [tree.fork_cow_tail_snapshot(tail) for _ in queries]
            shared = len({id(fork) for fork in forks}) == 4 and all(
                fork is not tail and fork.k_tail is tail.k_tail and fork.v_tail is tail.v_tail
                and fork.boundary_snapshot is boundary and fork.tail_tokens == trunk[8:]
                for fork in forks
            )
            depths = tuple(tree.match_longest_resumable(query).matched_tokens for query in queries)
            hits = sum(depth == expected for depth, expected in zip(depths, (12, 11, 11, 11)))
            miss = tree.match_longest_resumable((98, 99)).matched_tokens == 0
            return hits, shared and miss and tree.stats()["splits"] == 1

        bench = _measure(workload, range(self._iterations))
        hits = sum(count for count, _ in bench.outcomes)
        expected = 4 * self._iterations
        return bench.row(
            name, hits == expected and all(ok for _, ok in bench.outcomes),
            "lookup_hit_rate", hits / expected,
            f"{hits}/{expected} correct lookups; mid-edge split and four zero-copy forks required",
        )

    def _speculation(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        tokens = rng.sample(range(10_000, 200_000), 64)
        corpus = SharedRepoSpanCorpusV3(chunk_size=64, overlap=0, clock=_clock)
        corpus.ingest_tokens("tenant", tokens)
        context = tokens[8:16]
        expected_span = tuple(tokens[16:23])
        tokenizer = _CharacterTokenizer()
        grammar = ToolJumpForwardDrafterV3(tokenizer)
        header = tokenizer.encode(f"{grammar.msg_start_marker}lookup{grammar.tool_json_marker}")
        expected_grammar = tuple(map(ord, '{"name":'[:7]))

        tuner = OnlineSpecDepthAutotunerV3(allowed_depths=(0, 3), exploration_c=0)
        fast_guard = DSparkNetSpeedupGuardV3(min_steps_before_bypass=1, probe_interval_steps=self._iterations + 1)
        slow_guard = DSparkNetSpeedupGuardV3(min_steps_before_bypass=1, probe_interval_steps=self._iterations + 1)
        for guard, regime, session, emitted, step_ms in (
            (fast_guard, "code_pld", "fast", 4, 2.0),
            (slow_guard, "prose", "slow", 1, 3.0),
        ):
            tuner.observe_step(
                1, regime, active_draft_k=0, topology_id=0, accepted_tokens_mean=1, step_ms=1.0
            )
            tuner.observe_step(
                1, regime, active_draft_k=3, topology_id=0,
                accepted_tokens_mean=emitted, step_ms=step_ms,
            )
            guard.observe_plain_step(1, 1.0)
            guard.observe_dspark_step((session,), (emitted,), step_ms=step_ms)

        def workload(_):
            grammar.reset()
            grammar.observe_accepted_tokens(header)
            jump = grammar.propose_jump_forward()
            repo, source = corpus.propose_cascaded("tenant", None, context)
            depth = tuner.recommend(1, "code_pld")
            cheap_plain = tuner.recommend(1, "prose")
            hinted = tuner.recommend(1, has_grammar_hint=jump.valid_len > 0)
            fast = fast_guard.decide_batch_mode(("fast",))
            slow = slow_guard.decide_batch_mode(("slow",))
            forced = slow_guard.decide_batch_mode(("slow",), has_grammar_or_pld_hint=(jump.valid_len > 0,))
            plain = cheap_plain.active_draft_k == 0
            # A periodic chain probe is valid even when ordinary drafting loses.
            probe = cheap_plain.active_draft_k == 3 and cheap_plain.reason == "acceptance_probe"
            return plain, (
                jump.valid_len == 7 and jump.tokens[:7] == expected_grammar
                and source == "repo_corpus" and repo.valid_len == 7 and repo.tokens[:7] == expected_span
                and depth.active_draft_k == 3 and (plain or probe)
                and hinted.reason == "grammar_hint"
                and fast.use_dspark and fast.estimated_net_speedup > 1.0
                and not slow.use_dspark and slow.estimated_net_speedup < 1.0
                and forced.use_dspark and forced.reason == "grammar_or_pld_hint"
            )

        bench = _measure(workload, range(self._iterations))
        correct = sum(ok for _, ok in bench.outcomes)
        plain_choices = sum(plain for plain, _ in bench.outcomes)
        return bench.row(
            name, correct == self._iterations and 4 * plain_choices >= 3 * self._iterations,
            "speedup_selection_accuracy", correct / self._iterations,
            f"{correct}/{self._iterations} correct cascades; {plain_choices} plain choices for slow traffic",
        )

    def _governor(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        governor = ClosedLoopServingGovernorV3()
        normal = MemoryTelemetrySample(30, 100, 0, 100, 0, 100)
        critical = MemoryTelemetrySample(97, 100, 0, 100, 0, 100)
        cases = (
            (ControlTickInputsV3(2, 0, 50.0, memory_sample=normal), "steady", 2, 1024, 16),
            (ControlTickInputsV3(2, 4, 220.0, memory_sample=normal), "itl_protective", 4, 512, 16),
            (ControlTickInputsV3(2, 4, 50.0, memory_sample=normal), "prefill_catchup", 1, 4096, 16),
            (ControlTickInputsV3(2, 4, 50.0, memory_sample=critical), "memory_emergency", 2, 256, 2),
        )

        def workload(case):
            inputs, regime, cadence, tokens, cap = case
            plan = governor.step(inputs)
            return (
                (plan.regime, plan.decode_steps_per_prefill, plan.prefill_token_budget, plan.max_batch_size_cap)
                == (regime, cadence, tokens, cap)
                and not plan.allow_background_replay and not plan.allow_idle_kv_defrag
                and (
                    regime != "memory_emergency"
                    or (plan.reject_new_background_qos and plan.proactive_hbm_evict_pages > 0
                        and "capped_prefill_budget_under_memory_pressure" in plan.overrides_applied)
                )
            )

        bench = _measure(workload, cases * self._iterations)
        correct = sum(bench.outcomes)
        count = len(bench.outcomes)
        return bench.row(
            name, correct == count, "conflict_override_accuracy", correct / count,
            f"{correct}/{count} correct steady, ITL, backlog, and critical-memory ticks",
        )

    def _defrag(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        planner = IdleKVDefragPlannerV3()

        def workload(_):
            allocator = ContiguousRunKVAllocatorV3(24)
            pool = allocator.allocate(24)
            allocator.free(pool[:16:2])
            pages = allocator.allocate(8)
            allocator.free(pool[16:])
            free_before = allocator.free_count
            plan = planner.plan_chain_defrag("idle", pages, allocator)
            valid = (
                bool(plan.moves) and plan.target_id == "idle"
                and len(set(plan.updated_page_table)) == len(pages)
                and allocator.free_count == free_before
                and plan.before_contiguity_ratio == measure_page_table_contiguity(pages)
                and plan.after_contiguity_ratio == measure_page_table_contiguity(plan.updated_page_table)
            )
            return plan.before_contiguity_ratio, plan.after_contiguity_ratio, valid

        bench = _measure(workload, range(self._iterations))
        before = sum(b for b, _, _ in bench.outcomes) / self._iterations
        after = sum(a for _, a, _ in bench.outcomes) / self._iterations
        return bench.row(
            name, all(ok and a > b for b, a, ok in bench.outcomes), "contiguity_lift", after - before,
            f"Mean contiguous-neighbor ratio {before:.3f} -> {after:.3f}",
        )

    def _moe(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        skewed = []
        for start in (0, 4):
            ids = list(range(start, start + 4)) * 16
            rng.shuffle(ids)
            skewed.append(np.asarray(ids, dtype=np.int32).reshape(-1, 4))

        def workload(_):
            analyzer = EP4ExpertLoadAnalyzerV3(num_layers=2, num_experts=16, tile_m=8)
            for layer, ids in enumerate(skewed):
                analyzer.observe_routing_batch(layer, ids)
            plan = analyzer.build_rebalance_plan()
            valid = all(
                sorted(layer.ravel().tolist()) == list(range(16))
                for layer in plan.chip_to_experts
            )
            return plan.before_mean_skew, plan.after_mean_skew, valid

        bench = _measure(workload, range(self._iterations))
        before = sum(b for b, _, _ in bench.outcomes) / self._iterations
        after = sum(a for _, a, _ in bench.outcomes) / self._iterations
        return bench.row(
            name, all(ok and a < b for b, a, ok in bench.outcomes), "tile_skew_reduction", before - after,
            f"Mean max/mean tile skew {before:.3f} -> {after:.3f}",
        )

    def _fleet(self, name: str, rng: Random) -> SubsystemBenchmarkRow:
        prefixes = [
            {"messages": [{"role": "user", "content": f"prefix-{rng.getrandbits(64):016x}"}]}
            for _ in range(self._iterations)
        ]

        def workload(body):
            ring = BoundedLoadConsistentHashRingV3(vnodes_per_replica=8, clock=_clock)
            hedger = TailLatencyHedgerAndBreakerV3(failure_threshold=1, clock=_clock)
            ring.upsert_replica(ReplicaHealthSnapshot("a", "http://a.invalid"))
            ring.upsert_replica(ReplicaHealthSnapshot("b", "http://b.invalid"))
            home = ring.route_request(body)
            reused = ring.route_request(body)
            hit = (
                home.key_kind == "prefix" and reused.replica_id == home.replica_id
                and reused.reason == "sticky_session"
            )
            ring.upsert_replica(ReplicaHealthSnapshot(
                home.replica_id, home.base_url, active_decode_sessions=28, max_batch_size=32
            ))
            spill = ring.route_request(body)
            scheduled = hedger.plan_hedge(home.replica_id, spill.replica_id)
            cancelled = not hedger.try_fire_scheduled_hedge(spill.replica_id, first_byte_received=True)
            fired = hedger.try_fire_scheduled_hedge(spill.replica_id)
            hedger.record_outcome(spill.replica_id, ok=False)
            blocked = hedger.plan_hedge(home.replica_id, spill.replica_id)
            return hit, (
                spill.replica_id != home.replica_id and spill.reason == "bounded_load_spillover"
                and scheduled.should_hedge and scheduled.hedge_delay_ms > 0 and cancelled and fired
                and not blocked.should_hedge and blocked.reason == "backup_unavailable"
            )

        bench = _measure(workload, prefixes)
        hits = sum(hit for hit, _ in bench.outcomes)
        return bench.row(
            name, hits == self._iterations and all(ok for _, ok in bench.outcomes),
            "affinity_hit_rate", hits / self._iterations,
            f"{hits}/{self._iterations} sticky prefix hits; spillover and hedge circuit must also pass",
        )


def _markdown_cell(value: str) -> str:
    return " ".join(value.replace("|", r"\|").splitlines())


def format_scorecard_markdown(scorecard: FullStackScorecardV3) -> str:
    """Render timing and invariant results without omitting failed rows."""
    status = "PASS" if scorecard.passed else "FAIL"
    lines = [
        f"# Full Stack Scorecard: {status}",
        "",
        f"Elapsed: {scorecard.total_elapsed_ms:.2f} ms",
        "",
        "| Subsystem | Status | Ops/sec | p50 (µs) | p99 (µs) | Metric | Value | Detail |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for row in scorecard.rows:
        lines.append(
            f"| {_markdown_cell(row.subsystem)} | {'PASS' if row.passed else 'FAIL'} "
            f"| {row.ops_per_sec:.1f} | {row.p50_us:.2f} | {row.p99_us:.2f} "
            f"| {_markdown_cell(row.key_metric_name)} | {row.key_metric_value:.4g} "
            f"| {_markdown_cell(row.detail)} |"
        )
    return "\n".join(lines)


def compare_scorecards(
    baseline: FullStackScorecardV3,
    candidate: FullStackScorecardV3,
    *,
    max_p99_regression_ratio: float = 2.0,
) -> dict[str, Any]:
    """Reject missing/failed subsystems and p99 latency above the allowed ratio."""
    if not isfinite(max_p99_regression_ratio) or max_p99_regression_ratio < 1.0:
        raise ValueError("max_p99_regression_ratio must be finite and at least 1")
    previous = {row.subsystem: row for row in baseline.rows}
    current = {row.subsystem: row for row in candidate.rows}
    regressions = []
    improvements = []
    for name in sorted(previous.keys() | current.keys()):
        old = previous.get(name)
        new = current.get(name)
        if new is None:
            regressions.append(f"{name}: missing from candidate")
        elif not new.passed:
            regressions.append(f"{name}: candidate invariant failed")
        elif old is None:
            improvements.append(f"{name}: added passing subsystem")
        elif not old.passed:
            improvements.append(f"{name}: invariant recovered")
        elif old.p99_us > 0 and new.p99_us > old.p99_us * max_p99_regression_ratio:
            regressions.append(f"{name}: p99 grew from {old.p99_us:.2f} to {new.p99_us:.2f} µs")
        elif 0 < new.p99_us < old.p99_us:
            improvements.append(f"{name}: p99 fell from {old.p99_us:.2f} to {new.p99_us:.2f} µs")
    if not candidate.passed and not regressions:
        regressions.append("candidate scorecard failed")
    return {"passed": not regressions, "regressions": regressions, "improvements": improvements}
