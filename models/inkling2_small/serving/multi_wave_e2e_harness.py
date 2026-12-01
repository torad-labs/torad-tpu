"""Exercise the real serving lifecycle with synthetic KV and in-process transport.

No model, TPU, HTTP server, or cloud VM is started. Tier transitions, persistence,
routing, handoff serialization, draft selection, and telemetry use production code.
"""
from __future__ import annotations

import asyncio
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any, Sequence

import ml_dtypes
import numpy as np

from models.inkling2_small.serving.disagg_kv_handoff import DisaggKVHandoffEndpointV3
from models.inkling2_small.serving.nvme_kv_tier import (
    NVMeKVTierV3,
    restore_into_tiered_and_prefix_cache,
    save_warm_restart_manifest,
)
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, compute_page_hashes
from models.inkling2_small.serving.prefix_fleet_router import (
    AsyncFleetHealthPollerV3,
    BoundedLoadConsistentHashRingV3,
)
from models.inkling2_small.serving.prompt_lookup_drafter import PromptLookupIndexV3
from models.inkling2_small.serving.proactive_compaction_cache import ProactiveCompactionCoordinatorV3
from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
from models.inkling2_small.serving.session_parking import (
    ParkedTurnMatch,
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
)
from models.inkling2_small.serving.slo_telemetry import RollingSLORecorderV3
from models.inkling2_small.serving.structured_tool_grammar import (
    ToolJumpForwardDrafterV3,
    blend_grammar_pld_dspark_batch,
)
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3


@dataclass(frozen=True)
class PhaseCheckResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class MultiWaveVerificationReportV3:
    passed: bool
    phases: tuple[PhaseCheckResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


def _check(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _kv(tokens: Sequence[int]) -> KVPage:
    """Distinct, reproducible narrow tensors with the production int8/BF16 layout."""
    ids = np.asarray(tokens, dtype=np.int64).reshape(1, 1, 1, -1)
    values = ids[..., None] + np.arange(8)
    return KVPage(
        ((values % 251) - 125).astype(np.int8),
        (((values * 3) % 253) - 126).astype(np.int8),
        ((ids % 17 + 1) / 32).astype(ml_dtypes.bfloat16),
        ((ids % 23 + 1) / 32).astype(ml_dtypes.bfloat16),
    )


def _boundary(tokens: Sequence[int]) -> BoundarySnapshot:
    state = np.asarray(tokens[-8:], dtype=np.float32)
    return BoundarySnapshot(conv_state=(state,), boundary_tokens=len(tokens))


def _tail(tokens: tuple[int, ...], page_size: int) -> SubPageTailSnapshot:
    trailing = tokens[-(len(tokens) % page_size):]
    kv = _kv(trailing)
    return SubPageTailSnapshot(
        kv.k, kv.v, kv.k_scales, kv.v_scales, trailing, len(tokens), _boundary(tokens),
    )


def _check_tensor(actual: np.ndarray, expected: np.ndarray, detail: str) -> None:
    _check(
        actual.dtype == expected.dtype and actual.shape == expected.shape
        and actual.tobytes() == expected.tobytes(),
        detail,
    )


def _check_page(actual: KVPage | None, tokens: Sequence[int], location: str) -> None:
    _check(actual is not None, f"{location}: missing KV page")
    expected = _kv(tokens)
    for field in ("k", "v", "k_scales", "v_scales"):
        _check_tensor(getattr(actual, field), getattr(expected, field), f"{location}: changed {field}")


class _CharacterTokenizer:
    """A fixed CPU fixture for grammar tokens, independent of a model pack."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(map(ord, text))

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(map(chr, token_ids))

    def get_vocab(self) -> dict[str, int]:
        return {"~": ord("~")}


class _Scenario:
    def __init__(self, root: Path, page_size: int, seed: int, num_agents: int, stack: ExitStack):
        self.root = root
        self.page_size = page_size
        self.num_agents = num_agents
        self.stack = stack
        self.now = 100.0
        self.corpus = SharedRepoSpanCorpusV3(clock=self.clock)
        rng = random.Random(seed)
        split = max(1, page_size // 2)
        self.parent = tuple(rng.randrange(128, 4096) for _ in range(2 * page_size + split))
        self.system = self.parent[:page_size + split]
        self.turns = [
            self.parent + (10_000 + agent,) * page_size
            for agent in range(max(4, num_agents))
        ]

    def clock(self) -> float:
        return self.now

    def replica(self, name: str, stack: ExitStack, nvme: NVMeKVTierV3 | None = None):
        tier = stack.enter_context(TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=1, head_dim=8,
            page_size=self.page_size, max_hbm_pages=self.num_agents + 3,
            max_host_pages=self.num_agents + 3, use_pinned_host=False,
            ttl_hot_s=10.0, ttl_warm_s=30.0, nvme_tier=nvme, clock=self.clock,
        ))
        cache = TurnAwarePrefixCacheV3(
            page_size=self.page_size, max_parked_turns=self.num_agents + 1, clock=self.clock,
            enable_radix_subpage=True,
        )
        return DisaggKVHandoffEndpointV3(name, tier, cache, clock=self.clock)

    def hashes(self, tokens: Sequence[int]) -> list[bytes]:
        return compute_page_hashes(tokens, page_size=self.page_size)

    def install_pages(self, replica: DisaggKVHandoffEndpointV3, tokens: tuple[int, ...]) -> list[int]:
        tier = replica.tiered_kv
        pages = []
        for i, h in enumerate(self.hashes(tokens)):
            phys = tier.phys_page(h)
            if phys is None:
                start = i * self.page_size
                phys = tier.insert_page(h, _kv(tokens[start:start + self.page_size]))
            pages.append(phys)
        return pages

    def pin_system(self, replica: DisaggKVHandoffEndpointV3) -> None:
        (phys,) = self.install_pages(replica, self.system)
        (h,) = self.hashes(self.system)
        cache = replica.prefix_cache
        cache.insert_or_pin_page(None, h, phys)
        cache.pin_prefix(self.system, tail_snapshot=_tail(self.system, self.page_size), name="system")
        cache.release_pages([h])

    def park(self, replica: DisaggKVHandoffEndpointV3, tokens: tuple[int, ...]) -> None:
        pages = self.install_pages(replica, tokens)
        tail = _tail(tokens, self.page_size)
        aligned = len(pages) * self.page_size
        replica.prefix_cache.commit_completed_turn(
            tokens, [*pages, -1], boundary_snapshot=tail.boundary_snapshot,
            aligned_boundary_snapshot=_boundary(tokens[:aligned]), tail_snapshot=tail,
            release_caller_pins=True,
        )

    def check_match(
        self, replica: DisaggKVHandoffEndpointV3, prompt: tuple[int, ...],
        prefix: tuple[int, ...], source: str,
    ) -> ParkedTurnMatch:
        cache = replica.prefix_cache
        match = cache.match_prompt(prompt)
        try:
            tag = f"{replica.replica_id}/{source}"
            hashes = self.hashes(prefix)
            _check(
                match.source == source and match.matched_tokens == len(prefix)
                and match.page_hashes == hashes,
                f"{tag}: got {match.source} covering {match.matched_tokens}, expected {len(prefix)} tokens",
            )
            _check(
                match.phys_pages == [replica.tiered_kv.phys_page(h) for h in hashes],
                f"{tag}: cache does not refer to live KV pages",
            )
            tail = match.tail_snapshot
            expected = _tail(prefix, self.page_size)
            _check(tail is not None and tail.tail_tokens == expected.tail_tokens, f"{tag}: wrong tail tokens")
            for field in ("k_tail", "v_tail", "k_sc_tail", "v_sc_tail"):
                _check_tensor(getattr(tail, field), getattr(expected, field), f"{tag}: changed {field}")
            boundary = match.boundary_snapshot
            _check(boundary is not None and boundary.boundary_tokens == len(prefix), f"{tag}: wrong boundary")
            _check_tensor(boundary.conv_state[0], expected.boundary_snapshot.conv_state[0], f"{tag}: changed state")
            return match
        finally:
            cache.release_pages(match.page_hashes)

    def prefix_and_cow(self, replica: DisaggKVHandoffEndpointV3) -> dict[str, Any]:
        self.pin_system(replica)
        cache = replica.prefix_cache
        _check(not cache.evict_pages(1), "eviction reclaimed the pinned system prefix")
        pin = self.check_match(replica, self.parent, self.system, "pinned_subpage")

        pages = self.install_pages(replica, self.parent)
        tail = _tail(self.parent, self.page_size)
        cache.insert_subpage_branch(
            self.parent, pages, boundary_snapshot=tail.boundary_snapshot, tail_snapshot=tail,
            already_cached_hashes=pin.page_hashes,
        )
        # match_prompt exercises the production radix COW path, which shares the
        # immutable host arrays while giving each sibling a separate snapshot.
        forks = [
            self.check_match(replica, turn, self.parent, "radix_subpage")
            for turn in self.turns[:4]
        ]
        snapshots = [fork.tail_snapshot for fork in forks]
        fields = ("k_tail", "v_tail", "k_sc_tail", "v_sc_tail")
        _check(
            len({id(snapshot) for snapshot in [*snapshots, tail]}) == 5
            and all(
                np.shares_memory(getattr(snapshot, field), getattr(tail, field))
                for snapshot in snapshots for field in fields
            ),
            "four sibling forks did not get independent COW handles over the same tail arrays",
        )
        self.park(replica, self.parent)
        return {
            "pinned_system_pages": pin.matched_pages, "cow_forks": len(forks),
            "fork_matched_tokens": forks[0].matched_tokens,
        }

    def spill_and_save(self, replica: DisaggKVHandoffEndpointV3, nvme: NVMeKVTierV3) -> dict[str, int]:
        tier = replica.tiered_kv
        hashes = self.hashes(self.parent)
        count = len(hashes)
        _check(tier.stats()["hbm_resident"] == count, "parent pages were not initially HBM-resident")
        self.now += 11
        swept = tier.sweep_ttls()
        host_only = int(tier.stats()["host_only"])
        _check(swept["demoted"] == count == host_only and swept["evicted"] == 0, "HBM to host demotion failed")
        for i, h in enumerate(hashes):
            start = i * self.page_size
            _check_page(tier.get_page(h), self.parent[start:start + self.page_size], "host")
        self.now += 21
        swept = tier.sweep_ttls()
        _check(nvme.flush(), "Tier-3 writes did not finish")
        spills = int(tier.stats()["nvme_spills"])
        _check(
            swept["evicted"] == spills == nvme.stats()["pages_on_disk"] == count
            and tier.stats()["entries"] == 0,
            "parent pages did not move exclusively to NVMe",
        )
        saved = save_warm_restart_manifest(self.root, prefix_cache=replica.prefix_cache, tiered_kv=tier, nvme=nvme)
        _check(
            saved["pinned_prefixes"] == saved["parked_turns"] == 1
            and saved["pages_written"] == count and saved["missing_pages"] == 0,
            f"incomplete warm-restart manifest: {saved}",
        )
        return {"host_only_pages": host_only, "nvme_spills": spills}

    def restore(self, replica: DisaggKVHandoffEndpointV3) -> dict[str, int]:
        tier, cache = replica.tiered_kv, replica.prefix_cache
        _check(not tier.stats()["entries"] and not cache.parked_turn_count(), "restart replica is not cold")
        restored = restore_into_tiered_and_prefix_cache(self.root, tiered_kv=tier, prefix_cache=cache)
        _check(
            restored["pinned_prefixes"] == restored["parked_turns"] == cache.parked_turn_count() == 1
            and restored["tiered_pages"] == len(self.hashes(self.parent)) and restored["missing_pages"] == 0,
            f"incomplete warm restart: {restored}",
        )
        self.check_match(replica, (*self.system, 20_000), self.system, "pinned_subpage")
        resumed = self.check_match(replica, self.turns[0], self.parent, "parked_turn")
        for i, h in enumerate(resumed.page_hashes):
            start = i * self.page_size
            _check_page(tier.get_page(h), self.parent[start:start + self.page_size], "restart")
        return {
            "restored_pins": restored["pinned_prefixes"], "restored_turns": restored["parked_turns"],
            "restored_pages": restored["tiered_pages"], "restart_resumed_tokens": resumed.matched_tokens,
        }

    async def spot_drain(self, source: DisaggKVHandoffEndpointV3) -> dict[str, Any]:
        target = self.replica("healthy", self.stack)
        ring = BoundedLoadConsistentHashRingV3(clock=self.clock)
        urls = {replica.replica_id: f"http://{replica.replica_id}" for replica in (source, target)}
        source_status = 200
        target_ready = False

        async def fetch(url):
            if url == urls[source.replica_id] + "/health":
                return (source_status, {"status": "draining" if source_status == 503 else "ok"})
            return (200, {"status": "ok", "scheduler_alive": target_ready})

        poller = AsyncFleetHealthPollerV3(ring, urls, fetch_fn=fetch, clock=self.clock)
        body = {"system": "Shared agent system", "messages": [{"role": "user", "content": "Continue"}]}
        await poller.poll_once()
        workload = self.turns[:self.num_agents]
        for i, tokens in enumerate(workload):
            sid = f"agent-{i}"
            decision = ring.route_request(body, {"x-session-id": sid})
            _check(decision.replica_id == source.replica_id, f"{sid} did not start on the Spot replica")
            self.check_match(source, tokens, self.parent, "parked_turn")
            self.park(source, tokens)

        self.pin_system(target)
        target_ready = True
        source_status = 503
        health = await poller.poll_once()
        _check(health[source.replica_id].draining, "health poller did not recognize the Spot drain")
        negotiations = 0
        system_hashes = set(self.hashes(self.system))

        async def negotiate(candidate_hashes):
            nonlocal negotiations
            negotiations += 1
            missing = target.filter_missing_page_hashes([bytes.fromhex(h) for h in candidate_hashes])
            _check(system_hashes.isdisjoint(missing), "target asked for already cached system pages")
            return [h.hex() for h in missing]

        async def push(bundle):
            return target.import_handoff_bundle(bundle)

        sent = deduped = wire = 0
        resumed_turns = []
        for i, tokens in enumerate(workload):
            sid = f"agent-{i}"
            decision = ring.route_request(body, {"x-session-id": sid})
            _check(
                decision.replica_id == target.replica_id and decision.reason == "spot_failover",
                f"{sid} did not fail over to the healthy replica on 503",
            )
            next_token = 20_000 + i
            prompt = (*tokens, next_token)
            before = target.prefix_cache.match_prompt(prompt)
            target.prefix_cache.release_pages(before.page_hashes)
            _check(before.matched_tokens < len(tokens), f"{sid} was already warm before the handoff")
            result = await source.ship_session_async(
                sid, tokens, negotiate_fn=negotiate, push_bundle_fn=push,
            )
            _check(
                result["session_id"] == sid and result["reason"] == "spot_drain"
                and result["pages_sent"] == result["pages_imported"] == (2 if i == 0 else 1)
                and result["pages_deduped"] > 0 and negotiations == i + 1,
                f"{sid}: wrong delta or negotiation count: {result}",
            )
            match = self.check_match(target, prompt, tokens, "parked_turn")
            for j, h in enumerate(match.page_hashes):
                start = j * self.page_size
                _check_page(target.tiered_kv.get_page(h), tokens[start:start + self.page_size], sid)
            resumed_turns.append((tokens, match.matched_tokens))
            sent += result["pages_sent"]
            deduped += result["pages_deduped"]
            wire += result["wire_bytes"]
        self.resumed_turns = resumed_turns
        return {
            "source_health_status": source_status, "resumed_turns": len(resumed_turns),
            "negotiations": negotiations, "pages_sent": sent, "pages_deduped": deduped, "wire_bytes": wire,
        }

    def proactive_compaction(self) -> dict[str, int]:
        # The archived repo span survives discarding the local lookup context.
        for tokens, _ in self.resumed_turns:
            self.corpus.ingest_tokens("agents", (*tokens[-8:], *map(ord, ' path":"sr')))
        system = {"role": "system", "content": "Preserve file paths and decisions."}
        history = [system]
        for i in range(24):
            history.extend((
                {"role": "user", "content": f"Inspect source file {i}."},
                {"role": "assistant", "content": f"File {i}: " + "verified dependency contract " * 24},
            ))
        warm = [*history, {"role": "user", "content": "Continue."}]

        def encode(messages):
            return list(range(sum(len(message["content"].split()) for message in messages)))

        coordinator = ProactiveCompactionCoordinatorV3(
            advertised_context=2000, keep_recent_groups=6, min_tokens_to_save=100, clock=self.clock,
        )
        planned = coordinator.maybe_plan_prewarm(warm, prompt_tokens=len(encode(warm)))
        job = coordinator.pop_next_prewarm_job()
        _check(planned is not None and job is not None and job.digest == planned[0], "prewarm job was not admitted")
        summary = "Verified dependency contracts; preserve each source path."
        checkpoint = coordinator.complete_prewarm_job(job.digest, summary, summary_tokens=len(summary.split()))
        _check(checkpoint is not None, "prewarm job did not publish a checkpoint")

        growth = [
            {"role": "user", "content": f"Resume agent {i} with {cached} cached tokens."}
            for i, (_, cached) in enumerate(self.resumed_turns[:4])
        ]
        request = [*history, *growth, {
            "role": "user", "content": "Your task is to create a detailed summary of the conversation.",
        }]
        compacted = coordinator.accelerate_compaction_request(request, encode_fn=encode)
        original, rewritten = len(encode(request)), len(encode(compacted.messages))
        _check(
            compacted.accelerated and compacted.checkpoint_digest == job.digest
            and compacted.messages[:1] == [system] and summary in compacted.messages[2]["content"]
            and compacted.messages[3:] == request[1 + job.covered_message_count:]
            and compacted.estimated_tokens_saved == original - rewritten > original / 2,
            "compaction did not reuse the checkpoint while preserving the exact recent history",
        )
        self.compacted_messages = compacted.messages
        return {
            "compaction_original_tokens": original, "compaction_rewritten_tokens": rewritten,
            "compaction_tokens_saved": compacted.estimated_tokens_saved,
        }

    def draft_and_slo(self) -> dict[str, Any]:
        tokenizer = _CharacterTokenizer()
        local = PromptLookupIndexV3()
        local.build(tokenizer.encode("\n".join(msg["content"] for msg in self.compacted_messages)))
        expected = tokenizer.encode('"path":"sr')
        draft_k = len(expected)
        recorder = RollingSLORecorderV3(clock=self.clock, ttft_slo_ms=100.0)
        grammar_count = repo_count = 0
        tools = [{"name": "Read", "input_schema": {
            "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": False,
        }}]
        for tokens, cached in self.resumed_turns:
            grammar = ToolJumpForwardDrafterV3(
                tokenizer, tools, msg_start_marker="^", tool_json_marker="!", msg_end_marker="~",
            )
            grammar.observe_accepted_tokens(tokenizer.encode('^Read!{"name":"Read","args":{'))
            proposal = grammar.propose_jump_forward(draft_k)
            pld, source = self.corpus.propose_cascaded("agents", local, tokens[-8:], draft_k=draft_k)
            # The corpus intentionally disagrees at the first byte. Grammar
            # must fix that position without overwriting the repo-supplied suffix.
            _check(source == "repo_corpus" and pld.valid_len == draft_k, "repo span did not survive compaction")
            drafts, q, origins = blend_grammar_pld_dspark_batch(
                [proposal], [pld], np.zeros((1, draft_k), np.int64), np.zeros((1, draft_k), np.float32),
            )
            accepted = drafts[0].tolist()
            grammar_tokens = int(np.count_nonzero(origins == 2))
            repo_tokens = int(np.count_nonzero(origins == 1))
            _check(
                accepted == expected and pld.tokens[0] != expected[0] and np.all(q == 1)
                and grammar_tokens > 0 and repo_tokens > 0,
                "draft blend did not produce the exact grammar-first, corpus-backed continuation",
            )
            grammar.observe_accepted_tokens(accepted + tokenizer.encode('c/demo.py"}}~'))
            _check(grammar.stats()["schema_validations_ok"] == 1, "blended tool call failed schema validation")
            grammar_count += grammar_tokens
            repo_count += repo_tokens
            recorder.record_request(
                tenant_id="agents", ttft_ms=25.0, tpot_ms=5.0, max_itl_ms=10.0,
                prompt_tokens=len(tokens) + 1, cached_tokens=cached,
                completion_tokens=len(accepted), pld_accepted=repo_tokens,
            )

        # A slower second tenant supplies a known bad sample and a 2:1 token-rate skew.
        recorder.record_request(
            tenant_id="background", ttft_ms=125.0, tpot_ms=5.0, max_itl_ms=10.0,
            completion_tokens=self.num_agents * draft_k // 2,
        )
        self.now += 1
        snap = recorder.snapshot()
        goodput = snap["goodput"]
        fairness = snap["jains_fairness_index"]
        exposition = recorder.render_prometheus()
        _check(
            goodput["good_requests"] == self.num_agents and goodput["total_requests"] == self.num_agents + 1
            and goodput["tokens_per_sec"] == self.num_agents * draft_k
            and snap["cached_tokens"] == sum(cached for _, cached in self.resumed_turns)
            and snap["pld_accepted_tokens"] == repo_count and isclose(fairness, 0.9),
            "rolling goodput, resumed-token, draft, or tenant-fairness metrics are inconsistent",
        )
        samples = set(exposition.splitlines())
        _check(
            f'inkling_goodput_ratio {goodput["good_ratio"]}' in samples
            and f'inkling_goodput_tokens_per_second {goodput["tokens_per_sec"]}' in samples
            and f"inkling_jains_fairness_index {fairness}" in samples
            and 'inkling_tenant_requests{tenant="agents"} ' + str(float(self.num_agents)) in samples,
            "Prometheus did not expose the measured goodput and fairness",
        )
        return {
            "grammar_tokens_accepted": grammar_count, "repo_tokens_accepted": repo_count,
            "goodput_requests": goodput["good_requests"], "goodput_ratio": goodput["good_ratio"],
            "goodput_tokens_per_second": goodput["tokens_per_sec"], "jains_fairness_index": fairness,
            "prometheus": exposition,
        }


class MultiWaveServingHarnessV3:
    """Run a deterministic serving scenario from a synchronous CPU test or CLI.

    By default the workspace is temporary. A supplied directory retains one
    fresh subdirectory per run for inspection of the persisted NVMe artifacts.
    """

    def __init__(self, *, work_dir: Path | str | None = None, page_size: int = 64, seed: int = 42):
        if page_size < 2:
            raise ValueError("page_size must allow a non-page-aligned tail (>= 2)")
        self.work_dir = None if work_dir is None else Path(work_dir)
        self.page_size = page_size
        self.seed = seed

    def run_full_lifecycle_scenario(self, *, num_agents: int = 8) -> MultiWaveVerificationReportV3:
        """Run four COW probes and complete/drain `num_agents` parked turns."""
        if num_agents < 1:
            raise ValueError("num_agents must be >= 1")
        started = time.perf_counter()
        phases = []
        phase = "prefix_and_cow"
        try:
            with ExitStack() as stack:
                if self.work_dir is None:
                    root = Path(stack.enter_context(TemporaryDirectory(prefix="multi-wave-")))
                else:
                    self.work_dir.mkdir(parents=True, exist_ok=True)
                    root = Path(mkdtemp(prefix="multi-wave-", dir=self.work_dir))
                scenario = _Scenario(root, self.page_size, self.seed, num_agents, stack)
                with ExitStack() as original:
                    disk = original.enter_context(NVMeKVTierV3(root, clock=scenario.clock))
                    source = scenario.replica("spot", original, disk)
                    phases.append(PhaseCheckResult(phase, True, scenario.prefix_and_cow(source)))
                    phase = "tiering_and_restart"
                    tier_metrics = scenario.spill_and_save(source, disk)
                source = scenario.replica("spot", stack)
                tier_metrics.update(scenario.restore(source))
                phases.append(PhaseCheckResult(phase, True, tier_metrics))

                phase = "spot_drain"
                phases.append(PhaseCheckResult(phase, True, asyncio.run(scenario.spot_drain(source))))
                phase = "proactive_compaction"
                phases.append(PhaseCheckResult(phase, True, scenario.proactive_compaction()))
                phase = "draft_and_slo"
                draft_metrics = scenario.draft_and_slo()
            phases.append(PhaseCheckResult(phase, True, draft_metrics))
        except Exception as exc:
            phases.append(PhaseCheckResult(phase, False, {}, f"{type(exc).__name__}: {exc}"))

        summary = {
            key: value for result in phases for key, value in result.metrics.items() if key != "prometheus"
        }
        summary.update(num_agents=num_agents, phases_passed=sum(result.passed for result in phases))
        return MultiWaveVerificationReportV3(
            all(result.passed for result in phases), tuple(phases),
            (time.perf_counter() - started) * 1000, summary,
        )


def format_e2e_report_markdown(report: MultiWaveVerificationReportV3) -> str:
    """Render concise Markdown; the full Prometheus exposition is in phase metrics."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Multi-wave serving lifecycle", "",
        f"**{status}** · {report.elapsed_ms:.2f} ms", "",
        "| Phase | Result | Evidence |", "| --- | --- | --- |",
    ]
    for phase in report.phases:
        evidence = phase.detail or ", ".join(
            f"{key}={value}" for key, value in phase.metrics.items() if key != "prometheus"
        )
        evidence = evidence.replace("|", r"\|").replace("\n", " ")
        result = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {phase.phase} | {result} | {evidence} |")
    return "\n".join(lines) + "\n"
