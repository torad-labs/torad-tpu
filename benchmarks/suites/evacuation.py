"""Exercise protocol handling and Spot evacuation with synthetic CPU KV pages.

The production renderer feeds a reversible fixture tokenizer. The Spot deadline
is simulated; signed warm-state and KV handoff bundles are really encoded,
authenticated, and imported, without sockets or a device mesh.
"""

from __future__ import annotations

import codecs
from copy import deepcopy
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace
from typing import Any

import ml_dtypes
import numpy as np

from torad_tpu.api.anthropic.tokens import AnthropicCountTokensPlannerV3
from torad_tpu.api.anthropic.breakpoints import AnthropicCacheBreakpointPlannerV3
from torad_tpu.models.inkling2_small.chat import END_SAMPLING, render_inkling2_prompt
from torad_tpu.cache.prefix.snapshots import AutoSystemPrefixDetectorV3, build_prefix_text
from torad_tpu.fleet.handoff import DisaggKVHandoffEndpointV3
from torad_tpu.cache.prefix.pages import BoundarySnapshot, compute_page_hashes
from torad_tpu.engine.sessions.checkpoint import CrossUpgradeWarmStateBundleV3
from torad_tpu.engine.sessions.parking import TurnAwarePrefixCacheV3
from torad_tpu.fleet.evacuation import EvacuableSessionCandidate, SpotPreemptionEvacuatorV3
from torad_tpu.api.streaming.stops import StopHoldbackResult, StreamingStopSequenceHoldbackV3
from torad_tpu.cache.offload.tiers import KVPage, TieredKVManagerV3
from torad_tpu.cache.transcript.continuity import TurnTranscriptTokenCache


@dataclass(frozen=True)
class Wave21PhaseResult:
    phase: str
    passed: bool
    metrics: dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class Wave21VerificationReportV3:
    passed: bool
    phases: tuple[Wave21PhaseResult, ...]
    elapsed_ms: float
    summary_metrics: dict[str, Any]


_PAGE_SIZE = 256
_SHARED_PAGES = 2
_END_TOKEN = 200_011
_ANCHOR_PAGES = 5
_WARM_EXPORT_MS = 120
_PAGE_TRANSFER_MS = 4_000  # Deliberately exercise nearly the entire 24s planning window.
_KEY = b"synthetic-wave-21-fixture-key"


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


class _FixtureTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False):
        ids = []
        for i, part in enumerate(text.split(END_SAMPLING)):
            if i:
                ids.append(_END_TOKEN)
            ids.extend(part.encode("utf-8"))
        return SimpleNamespace(ids=ids)


@dataclass(frozen=True)
class _Turn:
    messages: list[dict[str, Any]]
    assistant: dict[str, Any]
    prompt_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    hashes: tuple[bytes, ...]


def _tamper(raw: bytes) -> bytes:
    return raw[:-1] + bytes((raw[-1] ^ 1,))


def _rejects_signature(operation) -> bool:
    try:
        operation()
    except PermissionError:
        return True
    return False


def _same_page(actual: KVPage, expected: KVPage) -> bool:
    return all(
        a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        for a, b in ((actual.k, expected.k), (actual.v, expected.v),
                     (actual.k_scales, expected.k_scales), (actual.v_scales, expected.v_scales))
    )


class _Run:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.tokenizer = _FixtureTokenizer()
        self.now = 0.0
        self.system: dict[str, Any] = {}
        self.tools: list[dict[str, Any]] | None = None
        self.effort: str | None = None
        self.shared_ids: tuple[int, ...] = ()
        self.clean_output = ""
        self.turns: dict[str, _Turn] = {}
        self.plan = None

    def clock(self) -> float:
        return self.now

    def _render(self, messages, *, tools=None, effort=None):
        return render_inkling2_prompt(messages, tools=tools, reasoning_effort=effort)

    def _ids(self, messages):
        return tuple(self.tokenizer.encode(self._render(messages, tools=self.tools, effort=self.effort)).ids)

    def count_tokens_digest_cache_and_compaction_advisory(self) -> dict[str, Any]:
        private_system = "Synthetic private system instruction."
        private_result = "Synthetic private result: café."
        private_schema = "Synthetic private tool description"
        body = {
            "model": "fixture-model",
            "system": [{"type": "text", "text": private_system, "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "lookup", "description": private_schema, "input_schema": {"type": "object"}}],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [
                {"role": "user", "content": "Find the fixture item."},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Check the fixture lookup.", "signature": "not rendered"},
                    {"type": "tool_use", "id": "call-wave21", "name": "lookup", "input": {"key": "é"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call-wave21", "content": private_result,
                     "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                    {"type": "text", "text": "Summarize the result in plain text."},
                ]},
            ],
        }
        counter = AnthropicCountTokensPlannerV3(clock=self.clock)
        messages, self.tools, self.effort = counter.normalize_count_tokens_body(body)
        initial_prefix = build_prefix_text(messages, self.tools, self.effort)
        padding = _PAGE_SIZE * _SHARED_PAGES - len(self.tokenizer.encode(initial_prefix).ids)
        _require(padding >= 0, "protocol fixture no longer fits the selected shared-prefix pages")
        body["system"][0]["text"] += " " * padding
        messages, self.tools, self.effort = counter.normalize_count_tokens_body(body)
        self.system = messages[0]
        prefix = build_prefix_text(messages, self.tools, self.effort)
        self.shared_ids = tuple(self.tokenizer.encode(prefix).ids)
        full = self._render(messages, tools=self.tools, effort=self.effort)
        expected_count = len(self.tokenizer.encode(full).ids)
        _require(full.startswith(prefix) and len(self.shared_ids) == _PAGE_SIZE * _SHARED_PAGES
                 and "<|message_tool|>lookup" in full and "Check the fixture lookup." in full,
                 "normalization lost a prompt segment or the shared system prefix")

        full_encodes = 0

        def encode(msgs, tools, effort):
            nonlocal full_encodes
            full_encodes += 1
            return len(self.tokenizer.encode(self._render(msgs, tools=tools, effort=effort)).ids)

        advertised = expected_count + expected_count // 10
        physical = advertised + 64
        miss = counter.count_tokens(body, encode_fn=encode, max_context=physical, advertised_context=advertised)
        equivalent = deepcopy(body)
        del equivalent["system"][0]["cache_control"]
        del equivalent["messages"][2]["content"][0]["cache_control"]
        hit = counter.count_tokens(equivalent, encode_fn=encode, max_context=physical, advertised_context=advertised)
        _require(not miss.cache_hit and hit.cache_hit and full_encodes == 1
                 and miss.input_tokens == hit.input_tokens == expected_count
                 and hit.recommend_compaction and not hit.exceeds_context
                 and hit.to_anthropic_response() == {"input_tokens": expected_count}
                 and hit.to_extended_headers()["X-Torad-Count-Cache"] == "HIT",
                 "count-token cache missed, changed the exact count, or dropped compaction advice")

        cache = counter._cache
        _require(len(cache) == 1 and all(
            isinstance(digest, bytes) and len(digest) == 32 and type(entry) is tuple and len(entry) == 2
            and entry[0] == expected_count and type(entry[0]) is int and type(entry[1]) is float
            for digest, entry in cache.items()), "count-token cache retained data beyond digest, count and expiry")
        retained = repr(vars(counter))
        leaks = sum(secret in retained for secret in (private_system, private_result, private_schema))
        _require(not leaks, "count-token planner retained raw prompt content")

        breakpoints = AnthropicCacheBreakpointPlannerV3()
        specs = breakpoints.extract_breakpoints(body)
        boundary_offsets = []

        def encode_prefix(msgs, include_tools):
            spec = specs[len(boundary_offsets)]
            text = self._render(msgs, tools=self.tools[:spec.tool_prefix_count] if include_tools else None,
                                effort=self.effort)
            _require(full.startswith(text), "a protocol cache breakpoint did not end at a rendered prefix")
            length = len(self.tokenizer.encode(text).ids)
            boundary_offsets.append(length)
            return length

        token_plan = breakpoints.resolve_token_offsets(
            specs, encode_prefix_len_fn=encode_prefix, total_prompt_tokens=hit.input_tokens,
        )
        _require(len(boundary_offsets) == 2 and boundary_offsets[0] == len(self.shared_ids)
                 and boundary_offsets[0] < boundary_offsets[1] < hit.input_tokens
                 and token_plan.breakpoints == ((boundary_offsets[0], 300.0, "5m"),
                                                (boundary_offsets[1], 3600.0, "1h")),
                 "request cache markers did not resolve to the real prefix offsets and TTLs")
        usage = breakpoints.attribute_usage(
            total_prompt_tokens=hit.input_tokens, matched_cached_tokens=boundary_offsets[0], token_plan=token_plan,
        )
        breakdown = usage.to_anthropic_usage_dict(output_tokens=0)
        _require(usage.cache_read_input_tokens == boundary_offsets[0]
                 and usage.ephemeral_5m_input_tokens == 0
                 and usage.ephemeral_1h_input_tokens == boundary_offsets[1] - boundary_offsets[0]
                 and sum(breakdown[field] for field in ("input_tokens", "cache_creation_input_tokens",
                                                        "cache_read_input_tokens")) == hit.input_tokens,
                 "cache breakpoint attribution did not partition the counted prompt")

        stats = counter.stats()
        return {
            "input_tokens": hit.input_tokens, "advertised_context": advertised,
            "count_cache_hits": stats["hits"], "count_cache_misses": stats["misses"], "full_encode_calls": full_encodes,
            "recommend_compaction": hit.recommend_compaction, "exceeds_physical_context": hit.exceeds_context,
            "retained_raw_prompt_fields": leaks, "breakpoint_ttls": tuple(point[2] for point in token_plan.breakpoints),
            "effective_session_ttl_seconds": token_plan.effective_session_ttl_seconds,
            "cache_read_input_tokens": usage.cache_read_input_tokens,
            "cache_creation_input_tokens": usage.cache_creation_input_tokens,
            "uncached_input_tokens": usage.input_tokens,
        }

    def streaming_aho_corasick_stop_holdback(self) -> dict[str, Any]:
        marker, visible = "🛑終わり", "Fixture lookup ✅"
        stream = StreamingStopSequenceHoldbackV3((marker, "終わり"))
        decoder = codecs.getincrementaldecoder("utf-8")()
        emitted = []
        prefix_len = 0
        for byte in (visible + marker + "hidden trailer").encode("utf-8"):
            delta = decoder.decode(bytes((byte,)), final=False)
            if delta and (prefix_len or delta == marker[0]):
                prefix_len += 1
            result = stream.push(delta)
            emitted.append(result.safe_to_emit)
            if 0 < prefix_len < len(marker):
                _require(result == StopHoldbackResult("", False, None, prefix_len),
                         "a partial Unicode stop leaked before the full match")
        self.clean_output = "".join(emitted)
        _require(self.clean_output == visible and result == StopHoldbackResult("", True, marker, 0)
                 and stream.flush_final() == result, "Unicode stop or post-stop silence was not preserved")

        overlap = StreamingStopSequenceHoldbackV3(("ababac", "babac"))
        _require(overlap.push("safe ababa") == StopHoldbackResult("safe ", False, None, 5)
                 and overlap.push("b") == StopHoldbackResult("ab", False, None, 4)
                 and overlap.push("ac ignored") == StopHoldbackResult("", True, "ababac", 0),
                 "overlap did not release only the part that stopped being a possible match")

        false_alarm = StreamingStopSequenceHoldbackV3(("STOP", "STORY"))
        _require(false_alarm.push("safe STO") == StopHoldbackResult("safe ", False, None, 3)
                 and false_alarm.push("ne ") == StopHoldbackResult("STOne ", False, None, 0)
                 and false_alarm.push("STO") == StopHoldbackResult("", False, None, 3)
                 and false_alarm.flush_final() == StopHoldbackResult("STO", False, None, 0)
                 and false_alarm.flush_final() == StopHoldbackResult("", False, None, 0),
                 "a false stop prefix was not emitted exactly once on disambiguation or EOS")

        stops = ("END", "END_ALL")
        whole = StreamingStopSequenceHoldbackV3(stops)
        split = StreamingStopSequenceHoldbackV3(stops[::-1])
        _require(whole.push("answer END_ALL trailer") == StopHoldbackResult("answer ", True, "END_ALL", 0)
                 and split.push("answer EN") == StopHoldbackResult("answer ", False, None, 2)
                 and split.push("D") == StopHoldbackResult("", True, "END", 0)
                 and split.push("_ALL") == StopHoldbackResult("", True, "END", 0),
                 "co-starting stops did not prefer the longest available complete match")
        return {
            "matched_streams": 4, "stop_prefix_leaks": 0, "false_alarm_eos_flushed": True,
            "unicode_stop_matched": result.matched_stop_sequence == marker, "same_start_longest_checked": True,
        }

    def _make_turn(self, session_id: str) -> _Turn:
        messages = [self.system, {"role": "user", "content": f"Fixture turn for {session_id}."}]
        prompt = self._ids(messages)
        assistant = {"role": "assistant", "content": self.clean_output}
        completed = self._ids([*messages, assistant])
        padding = (_SHARED_PAGES + 1) * _PAGE_SIZE - len(completed)
        _require(padding >= 0, "session fixture no longer fits its private KV page")
        assistant["content"] += " " * padding
        completed = self._ids([*messages, assistant])
        _require(completed[:len(prompt)] == prompt and prompt[:len(self.shared_ids)] == self.shared_ids
                 and completed[-1] == _END_TOKEN and len(completed) == _PAGE_SIZE * (_SHARED_PAGES + 1),
                 "session fixture does not share the aligned system chain and exact committed turn")
        hashes = tuple(compute_page_hashes(completed, page_size=_PAGE_SIZE))
        return _Turn(messages, assistant, prompt, completed, hashes)

    def spot_30s_evacuation_and_shared_page_knapsack(self) -> dict[str, Any]:
        workload = (
            ("background", "background", 100, False), ("offline-batch", "standard", 500, True),
            ("interactive-short", "interactive", 3_200, False), ("critical-long", "critical", 15_000, False),
            ("interactive-long", "interactive", 8_000, False), ("standard-parked", "standard", 0, False),
            ("zz-standard-overflow", "standard", 0, False),
        )
        candidates = []
        for session, qos, duration, offline in workload:
            turn = self.turns[session] = self._make_turn(session)
            candidates.append(EvacuableSessionCandidate(
                session, "fixture-tenant", qos, len(turn.token_ids), turn.hashes, duration, offline,
            ))
        first_hashes = candidates[0].page_hashes[:_SHARED_PAGES]
        _require(len(first_hashes) == _SHARED_PAGES
                 and all(c.page_hashes[:_SHARED_PAGES] == first_hashes for c in candidates)
                 and len({c.page_hashes[-1] for c in candidates}) == len(candidates),
                 "source workload did not have a shared system chain and distinct private KV")
        evacuator = SpotPreemptionEvacuatorV3(
            deadline_budget_ms=24_000, warm_bundle_export_ms=_WARM_EXPORT_MS,
            page_transfer_ms=_PAGE_TRANSFER_MS, page_size=_PAGE_SIZE,
        )
        plan = self.plan = evacuator.build_evacuation_plan(
            candidates, healthy_peer_replicas=("spot-1", "anchor-0"),
            peer_free_kv_pages={"spot-1": 8, "anchor-0": _ANCHOR_PAGES},
        )
        _require(plan.abort_immediately_session_ids == ("background", "offline-batch")
                 and plan.finish_in_place_session_ids == ("interactive-short",)
                 and plan.evacuate_kv_sessions == ("critical-long", "interactive-long", "standard-parked")
                 and plan.target_peer_replica == "anchor-0" and plan.export_warm_state_bundle,
                 "evacuation did not shed, drain, and prioritize the expected sessions on the anchor")
        chains = [self.turns[session].hashes for session in plan.evacuate_kv_sessions]
        ordered = tuple(dict.fromkeys(digest.hex() for chain in chains for digest in chain))
        total = max(c.estimated_remaining_decode_ms for c in candidates
                    if c.session_id in plan.finish_in_place_session_ids) + _WARM_EXPORT_MS + plan.estimated_transfer_ms
        logical_pages = sum(map(len, chains))
        _require(ordered == plan.ordered_unique_page_hashes_to_push
                 and len(ordered) == _ANCHOR_PAGES < logical_pages
                 and total < plan.deadline_budget_ms < 30_000
                 and total + _PAGE_TRANSFER_MS > plan.deadline_budget_ms
                 and math.isclose(plan.estimated_prefill_ms_saved, logical_pages * _PAGE_SIZE / 38),
                 "evacuation charged the wrong shared pages or exceeded peer deadline/capacity")
        return {
            "target_peer": plan.target_peer_replica, "deadline_budget_ms": plan.deadline_budget_ms,
            "abort_immediately": plan.abort_immediately_session_ids,
            "finish_in_place": plan.finish_in_place_session_ids, "evacuated_sessions": plan.evacuate_kv_sessions,
            "anchor_free_pages": _ANCHOR_PAGES, "unique_pages_to_push": len(ordered),
            "shared_prefix_pages": len(first_hashes), "logical_pages_saved": logical_pages,
            "estimated_transfer_ms": plan.estimated_transfer_ms, "estimated_total_evacuation_ms": total,
        }

    def _tier(self, capacity):
        return TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=1, head_dim=2, page_size=_PAGE_SIZE,
            max_hbm_pages=capacity, max_host_pages=1, use_pinned_host=False, clock=self.clock,
        )

    def _peer(self, name, manager):
        return DisaggKVHandoffEndpointV3(
            name, manager, TurnAwarePrefixCacheV3(page_size=_PAGE_SIZE, compact_snapshots=False, clock=self.clock),
            hmac_secret=_KEY, clock=self.clock,
        )

    def peer_kv_push_and_signed_warm_state_recovery(self) -> dict[str, Any]:
        plan = self.plan
        selected = plan.evacuate_kv_sessions
        source_turns = TurnTranscriptTokenCache(clock=self.clock)
        source_pins = AutoSystemPrefixDetectorV3(
            tokenizer=self.tokenizer, min_prefix_tokens=len(self.shared_ids), min_occurrences=2,
        )
        for session in selected:
            turn = self.turns[session]
            source_pins.observe(turn.messages, tools=self.tools, prompt_tokens=turn.prompt_ids,
                                reasoning_effort=self.effort)
            source_turns.record_completed_turn(
                turn.messages, turn.assistant, turn.prompt_ids, turn.token_ids[len(turn.prompt_ids):-1],
                _END_TOKEN, tools=self.tools, reasoning_effort=self.effort,
            )

        warm = CrossUpgradeWarmStateBundleV3.export_bytes(
            auto_pin_detector=source_pins, turn_token_cache=source_turns, hmac_secret=_KEY, compress=False,
        )
        target_turns = TurnTranscriptTokenCache(clock=self.clock)
        target_pins = AutoSystemPrefixDetectorV3(min_prefix_tokens=len(self.shared_ids))

        def import_warm(raw):
            return CrossUpgradeWarmStateBundleV3.import_bytes(
                raw, auto_pin_detector=target_pins, turn_token_cache=target_turns, hmac_secret=_KEY,
            )

        tampered_warm = _rejects_signature(lambda: import_warm(_tamper(warm)))
        _require(tampered_warm and not target_pins.pinned and target_turns.stats()["entries"] == 0,
                 "tampered warm state changed the destination before authentication")
        warm_result = import_warm(warm)
        _require(warm_result.pins_restored == 1 and warm_result.turn_entries_restored == 2 * len(selected)
                 and warm_result.replay_pin_queue[0][1] == self.shared_ids
                 and target_pins.pinned == source_pins.pinned, "warm-state import lost the system pin or transcript entries")

        capacity = len({digest for turn in self.turns.values() for digest in turn.hashes})
        expected_pages = {}
        boundaries = {}
        with self._tier(capacity) as source_tier, self._tier(_ANCHOR_PAGES) as target_tier:
            source = self._peer("preempting-spot", source_tier)
            target = self._peer(plan.target_peer_replica, target_tier)
            for ordinal, (session, turn) in enumerate(self.turns.items()):
                physical = []
                for digest in turn.hashes:
                    if digest not in expected_pages:
                        k = self.rng.integers(-32, 32, size=(1, 1, 1, _PAGE_SIZE, 2), dtype=np.int8)
                        scales = np.ones(k.shape[:-1], dtype=ml_dtypes.bfloat16)
                        page = expected_pages[digest] = KVPage(k, -k, scales, scales.copy())
                        source_tier.insert_page(digest, page)
                    physical.append(source_tier.phys_page(digest))
                conv = np.array((ordinal, len(turn.token_ids)), dtype=np.float32)
                boundary = boundaries[session] = BoundarySnapshot(conv_state=(conv,), boundary_tokens=len(turn.token_ids))
                source.prefix_cache.commit_completed_turn(
                    turn.token_ids, physical, boundary_snapshot=boundary, aligned_boundary_snapshot=boundary,
                    release_caller_pins=True,
                )
                source.remember_session(session, turn.token_ids)

            planned = tuple(bytes.fromhex(digest) for digest in plan.ordered_unique_page_hashes_to_push)
            sent = []
            tampered_kv = False
            for session in selected:
                turn = self.turns[session]
                missing = target.filter_missing_page_hashes(turn.hashes)
                _require(tuple(missing) == planned[len(sent):len(sent) + len(missing)],
                         "peer negotiation disagreed with the planned unique KV order")
                wire = source.export_handoff_bundle(session, turn.token_ids, missing_hashes_only=missing)
                if not sent:
                    tampered_kv = _rejects_signature(lambda: target.import_handoff_bundle(_tamper(wire)))
                    _require(tampered_kv and target_tier.stats()["entries"] == 0,
                             "tampered handoff installed KV before authentication")
                receipt = target.import_handoff_bundle(wire)
                _require(receipt["session_id"] == session and receipt["pages_imported"] == len(missing)
                         and receipt["pages_total"] == len(turn.hashes), "peer receipt lost a session or page")
                sent.extend(missing)
            _require(tuple(sent) == planned and target_tier.stats()["hbm_pages_used"] == len(planned)
                     and not target.filter_missing_page_hashes(planned),
                     "receiver did not materialize exactly the planned pages within its capacity")
            bit_exact = 0
            for digest in planned:
                restored = target_tier.get_page(digest)
                _require(restored is not None and _same_page(restored, expected_pages[digest]),
                         "peer KV did not match the sender's arrays bit for bit")
                bit_exact += 1

            verified_turns = 0
            for session in selected:
                turn = self.turns[session]
                match = target.prefix_cache.match_prompt((*turn.token_ids, 987))
                _require(match.source == "parked_turn" and match.matched_tokens == len(turn.token_ids)
                         and tuple(match.page_hashes) == turn.hashes
                         and np.array_equal(match.boundary_snapshot.conv_state[0], boundaries[session].conv_state[0]),
                         "the peer could not resume the parked turn at its boundary")
                target.prefix_cache.release_pages(match.page_hashes)

                completed = [*turn.messages, turn.assistant]
                original = target_turns.encode_with_continuity(
                    None, completed, tools=self.tools, reasoning_effort=self.effort,
                )
                followup = {"role": "user", "content": "Continue from the restored turn."}

                class SuffixTokenizer:
                    def encode(inner_self, text, *, add_special_tokens=False):
                        _require(followup["content"] in text and "Synthetic private system instruction." not in text,
                                 "continuity re-encoded the full prompt instead of the appended turn")
                        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

                extended = [*completed, followup]
                continued = target_turns.encode_with_continuity(
                    SuffixTokenizer(), extended, tools=self.tools, reasoning_effort=self.effort,
                )
                _require(tuple(original) == turn.token_ids and tuple(continued) == self._ids(extended),
                         "restored continuity did not reproduce the exact token stream")
                verified_turns += 1

            tx, rx = source.stats(), target.stats()
            _require(tx["pages_exported"] == rx["pages_imported"] == bit_exact == len(planned)
                     and tx["bytes_exported"] == rx["bytes_imported"]
                     and tx["pages_deduped_by_negotiation"] == sum(len(self.turns[s].hashes) for s in selected) - bit_exact
                     and rx["bundles_imported"] == len(selected), "peer traffic did not agree with the evacuation plan")
            parked = target.prefix_cache.parked_turn_count()

        return {
            "peer_replica": plan.target_peer_replica,
            "pages_sent": tx["pages_exported"], "pages_received": rx["pages_imported"], "bit_exact_pages": bit_exact,
            "deduplicated_page_copies": tx["pages_deduped_by_negotiation"], "parked_turns_restored": parked,
            "continued_turns": verified_turns,
            "warm_pins_restored": warm_result.pins_restored, "warm_turn_entries_restored": warm_result.turn_entries_restored,
            "tampered_warm_state_rejected": tampered_warm, "tampered_kv_bundle_rejected": tampered_kv,
        }


class Wave21ProtocolAndEvacuationHarnessV3:
    def __init__(self, *, seed: int = 31):
        self.seed = seed

    def run_all_phases(self) -> Wave21VerificationReportV3:
        started = time.perf_counter()
        scenario = _Run(self.seed)
        phases = []
        failed = None
        for check in (
            scenario.count_tokens_digest_cache_and_compaction_advisory,
            scenario.streaming_aho_corasick_stop_holdback,
            scenario.spot_30s_evacuation_and_shared_page_knapsack,
            scenario.peer_kv_push_and_signed_warm_state_recovery,
        ):
            name = check.__name__
            if failed is not None:
                phases.append(Wave21PhaseResult(name, False, {}, f"Not run: {failed} failed"))
                continue
            try:
                metrics = check()
            except Exception as exc:
                failed = name
                phases.append(Wave21PhaseResult(name, False, {}, f"{type(exc).__name__}: {exc}"))
            else:
                phases.append(Wave21PhaseResult(name, True, metrics))
        summary = {key: value for phase in phases for key, value in phase.metrics.items()}
        summary["phases_passed"] = sum(phase.passed for phase in phases)
        return Wave21VerificationReportV3(
            failed is None, tuple(phases), (time.perf_counter() - started) * 1000, summary,
        )


def format_wave_21_markdown(report: Wave21VerificationReportV3) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Wave 21 protocol and Spot evacuation verification", "",
        f"**{status}** · {report.elapsed_ms:.2f} ms", "",
        "| Phase | Result | Evidence |", "| --- | --- | --- |",
    ]
    for phase in report.phases:
        evidence = phase.detail or ", ".join(f"{key}={value}" for key, value in phase.metrics.items())
        evidence = " ".join(evidence.splitlines()).replace("|", r"\|")
        name = " ".join(phase.phase.splitlines()).replace("|", r"\|")
        verdict = "PASS" if phase.passed else "FAIL"
        lines.append(f"| {name} | {verdict} | {evidence} |")
    return "\n".join(lines) + "\n"
