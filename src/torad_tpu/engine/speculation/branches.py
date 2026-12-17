# cython: annotation_typing=False
"""Admission and choice aggregation for single-prefill, multi-sample requests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import blake2s
from math import inf, isfinite, isnan
from operator import index
from typing import Any


_GREEDY_THRESHOLD = 1e-5
_SEED_SPACE = 1 << 31


@dataclass(frozen=True)
class ForkExecutionPlanV3:
    """Physical branch zero is the prefill leader; followers reuse its aligned pages."""

    requested_n: int
    tpu_branches_to_run: int
    greedy_deduplicated: bool
    shared_aligned_pages: int
    extra_tail_pages_needed: int
    branch_session_ids: tuple[str, ...]
    branch_seeds: tuple[int, ...]


@dataclass(frozen=True)
class CandidateBranchOutcome:
    choice_index: int
    content: str
    reasoning_content: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str = "stop"
    completion_tokens: int = 0
    mean_logprob: float | None = None
    schema_valid: bool = True


def _branch_seeds(request_id: str, base_seed: int, count: int) -> tuple[int, ...]:
    material = json.dumps((request_id, base_seed), ensure_ascii=True, separators=(",", ":"))
    request_hash = blake2s(material.encode("ascii"), digest_size=4)
    seeds = []
    used = set()
    for branch in range(count):
        fingerprint = request_hash.copy()
        fingerprint.update(branch.to_bytes(4, "big"))
        seed = int.from_bytes(fingerprint.digest(), "big") % _SEED_SPACE
        # A collision cannot give two branches the same RNG stream. Existing
        # branch seeds do not change when a caller requests more choices.
        while seed in used:
            seed = (seed + 1) % _SEED_SPACE
        seeds.append(seed)
        used.add(seed)
    return tuple(seeds)


def _choice_indices(plan: ForkExecutionPlanV3, physical_index: int) -> range | tuple[int, ...]:
    physical_index = index(physical_index)
    if not 0 <= physical_index < plan.tpu_branches_to_run:
        raise ValueError("branch index is outside the execution plan")
    return range(plan.requested_n) if plan.greedy_deduplicated else (physical_index,)


def _format_message(outcome: CandidateBranchOutcome) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": outcome.content or (None if outcome.tool_calls else ""),
    }
    if outcome.reasoning_content:
        message["reasoning_content"] = outcome.reasoning_content
    if outcome.tool_calls:
        # Tool indexes belong to streamed deltas, not the final message.
        message["tool_calls"] = deepcopy([
            {key: value for key, value in call.items() if key != "index"}
            for call in outcome.tool_calls
        ])
    return message


class ParallelSampleForkCoordinatorV3:
    """Plan from an allocator snapshot without taking slots or pinning pages itself."""

    def __init__(self, *, page_size: int = 1024, max_n_per_request: int = 8) -> None:
        self._page_size = index(page_size)
        self._max_n = index(max_n_per_request)
        if self._page_size <= 0:
            raise ValueError("page_size must be positive")
        if not 1 <= self._max_n <= _SEED_SPACE:
            raise ValueError("max_n_per_request must fit the 31-bit branch seed space")

    def plan_fork(
        self,
        base_request_id: str,
        prompt_token_count: int,
        *,
        n: int = 1,
        temperature: float = 0.0,
        base_seed: int = 0,
        free_slots: int = 32,
        free_kv_pages: int = 1024,
        max_completion_tokens: int = 512,
    ) -> ForkExecutionPlanV3:
        """Budget shared prompt pages once and private tail/decode pages per branch.

        The caller must reserve against the same allocator snapshot, prefill
        branch zero, and pin its aligned pages for each follower before starting
        decode. A partial leader tail is copied before any branch writes to it.
        """
        n = index(n)
        prompt = index(prompt_token_count)
        completion = index(max_completion_tokens)
        temperature = float(temperature)
        if not isinstance(base_request_id, str) or not base_request_id:
            raise ValueError("base_request_id must be a nonempty string")
        if not 1 <= n <= self._max_n:
            raise ValueError(f"n must be between 1 and {self._max_n}")
        if prompt <= 0 or completion < 0:
            raise ValueError("prompt must be nonempty and completion budget nonnegative")
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")

        deduplicated = n > 1 and temperature <= _GREEDY_THRESHOLD
        branches = 1 if deduplicated else n
        available_slots = index(free_slots)
        if branches > available_slots:
            raise BufferError(f"fork needs {branches} decode slots, only {available_slots} free")

        aligned, tail = divmod(prompt, self._page_size)
        private_per_branch = (tail + completion + self._page_size - 1) // self._page_size
        required_pages = aligned + branches * private_per_branch
        available_pages = index(free_kv_pages)
        if required_pages > available_pages:
            raise BufferError(f"fork needs {required_pages} KV pages, only {available_pages} free")

        return ForkExecutionPlanV3(
            requested_n=n,
            tpu_branches_to_run=branches,
            greedy_deduplicated=deduplicated,
            shared_aligned_pages=aligned,
            extra_tail_pages_needed=branches - 1 if tail else 0,
            branch_session_ids=tuple(f"{base_request_id}:fork:{i}" for i in range(branches)),
            branch_seeds=_branch_seeds(base_request_id, index(base_seed), branches),
        )

    def expand_and_format_openai_choices(
        self, plan: ForkExecutionPlanV3, branch_outcomes: Sequence[CandidateBranchOutcome]
    ) -> tuple[list[dict[str, Any]], int]:
        """Format a complete response with usage for physical executions only."""
        ordered = sorted(branch_outcomes, key=lambda outcome: outcome.choice_index)
        if [index(outcome.choice_index) for outcome in ordered] != list(range(plan.tpu_branches_to_run)):
            raise ValueError("expected exactly one outcome for every physical branch index")

        actual_tokens = 0
        choices = []
        for outcome in ordered:
            tokens = index(outcome.completion_tokens)
            if tokens < 0:
                raise ValueError("completion_tokens must be nonnegative")
            actual_tokens += tokens
            for choice_index in _choice_indices(plan, outcome.choice_index):
                choices.append({
                    "index": choice_index,
                    "message": _format_message(outcome),
                    "finish_reason": outcome.finish_reason,
                })
        return choices, actual_tokens

    def format_openai_delta_choices(
        self,
        plan: ForkExecutionPlanV3,
        branch_index: int,
        delta: Mapping[str, Any],
        *,
        finish_reason: str | None = None,
    ) -> list[dict[str, Any]]:
        """Map one physical branch's event to the choices for an OpenAI SSE chunk."""
        return [
            {"index": choice_index, "delta": deepcopy(dict(delta)), "finish_reason": finish_reason}
            for choice_index in _choice_indices(plan, branch_index)
        ]

    @staticmethod
    def select_best_candidate(outcomes: Sequence[CandidateBranchOutcome]) -> CandidateBranchOutcome:
        """Prefer valid, complete, confident responses, then the lowest choice index."""
        def rank(outcome):
            confidence = outcome.mean_logprob
            if confidence is None or isnan(confidence):
                confidence = -inf
            if outcome.finish_reason in ("stop", "tool_calls"):
                completion_tier = 2
            elif outcome.finish_reason == "length":
                completion_tier = 1
            else:
                completion_tier = 0
            return outcome.schema_valid, completion_tier, confidence, -outcome.choice_index

        return max(outcomes, key=rank)
