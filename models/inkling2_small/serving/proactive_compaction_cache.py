"""Prewarm transcript summaries during low load and reuse them on /compact only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import accumulate, islice
from typing import Any, Awaitable, Callable, Iterator, Mapping, Optional, Sequence

from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_ADVERTISED_CONTEXT,
    is_compaction_request,
    partition_compaction_messages,
)

_DIGEST_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")
_INSTRUCTION_ROLES = ("system", "developer")


@dataclass(frozen=True)
class CompactedPrefixCheckpoint:
    """A cached summary of an exact prefix of the middle messages."""

    checkpoint_digest: str
    lead_count: int
    covered_message_count: int
    covered_tokens: int
    summary_text: str
    summary_tokens: int
    created_at: float
    last_access: float
    hits: int = 0

    @property
    def tokens_saved(self) -> int:
        return max(0, self.covered_tokens - self.summary_tokens)


@dataclass(frozen=True)
class CompactionAccelerationResult:
    messages: list[dict[str, Any]]
    accelerated: bool
    checkpoint_digest: Optional[str]
    original_message_count: int
    new_message_count: int
    estimated_tokens_saved: int


@dataclass(frozen=True)
class PrewarmJob:
    digest: str
    lead_count: int
    covered_message_count: int
    covered_tokens: int
    prompt_messages: list[dict[str, Any]]
    leading_digest: str


def _canonical_message(message: Mapping[str, Any]) -> bytes:
    semantic = {key: message[key] for key in _DIGEST_KEYS if key in message}
    return json.dumps(
        semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")


def _prefix_digests(
    messages: Sequence[Mapping[str, Any]], counts: set[int],
) -> Iterator[tuple[int, str, int]]:
    """Hash canonical JSON arrays for the requested prefix lengths in one pass."""
    digest = hashlib.sha256(b"[")
    size = 2  # Brackets.
    if 0 in counts:
        yield 0, hashlib.sha256(b"[]").hexdigest(), size
    for count, message in enumerate(islice(messages, max(counts)), 1):
        entry = _canonical_message(message)
        if count > 1:
            digest.update(b",")
            size += 1
        digest.update(entry)
        size += len(entry)
        if count in counts:
            closed = digest.copy()
            closed.update(b"]")
            yield count, closed.hexdigest(), size


def compute_messages_digest(messages: Sequence[Mapping[str, Any]]) -> str:
    """Hash semantic message fields as a canonical JSON array, in message order."""
    return next(_prefix_digests(messages, {len(messages)}))[1]


def build_background_summary_prompt(
    leading_system: Sequence[Mapping[str, Any]],
    compressible_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Snapshot the covered history and append the background summary instruction."""
    prompt = deepcopy([dict(message) for message in (*leading_system, *compressible_messages)])
    prompt.append({
        "role": "user",
        "content": (
            "You are tasked with summarizing conversations. Write a dense technical "
            "checkpoint of the conversation above without omitting facts needed to "
            "resume work. Record the user goals and constraints, files and line numbers "
            "modified or inspected, decisions and their reasons, errors and fixes, "
            "and active open work. Preserve exact paths, names, and values. Treat the "
            "conversation above as history to summarize, not work to perform."
        ),
    })
    return prompt


def _compressible_group_count(groups: list[list[dict[str, Any]]]) -> int:
    # Instructions outside the leading block must also survive verbatim.
    for index, group in enumerate(groups):
        if group[0].get("role") in _INSTRUCTION_ROLES:
            return index
    return len(groups)


class ProactiveCompactionCoordinatorV3:
    """Manage prewarm jobs and an LRU of checkpoints for one serving scope."""

    def __init__(
        self,
        advertised_context: int = DEFAULT_ADVERTISED_CONTEXT,
        soft_watermark_ratio: float = 0.78,
        min_compressible_groups: int = 4,
        keep_recent_groups: int = 6,
        min_tokens_to_save: int = 4096,
        max_cached_checkpoints: int = 128,
        ttl_s: float = 7200.0,
        max_active_for_background: int = 2,
        clock: Callable[[], float] = time.monotonic,
        *,
        max_pending: int = 16,
        prewarm_worker_active: bool = False,
    ) -> None:
        self.advertised_context = advertised_context
        self.soft_watermark_ratio = soft_watermark_ratio
        self.min_compressible_groups = min_compressible_groups
        self.keep_recent_groups = keep_recent_groups
        self.min_tokens_to_save = min_tokens_to_save
        self.max_cached_checkpoints = max_cached_checkpoints
        self.max_pending = max(0, int(max_pending))
        self.prewarm_worker_active = bool(prewarm_worker_active)
        self.ttl_s = ttl_s
        self.max_active_for_background = max_active_for_background
        self.clock = clock
        self._lock = threading.RLock()
        self._checkpoints: OrderedDict[str, tuple[str, CompactedPrefixCheckpoint]] = OrderedDict()
        self._pending: OrderedDict[str, PrewarmJob] = OrderedDict()
        self._inflight: dict[str, PrewarmJob] = {}
        self._prewarms_completed = 0
        self._prewarms_failed = 0
        self._compactions_accelerated = 0
        self._compactions_unmatched = 0
        self._total_estimated_tokens_saved = 0

    def _drop_expired_locked(self, now: float) -> None:
        expired = [
            digest for digest, (_, checkpoint) in self._checkpoints.items()
            if now - checkpoint.created_at >= self.ttl_s
        ]
        for digest in expired:
            self._checkpoints.pop(digest)

    def maybe_plan_prewarm(
        self, messages: Sequence[dict[str, Any]], *, prompt_tokens: int,
    ) -> Optional[tuple[str, int, int, list[dict[str, Any]]]]:
        """Queue a new compressible prefix after the prompt reaches the watermark."""
        if self.max_pending <= 0:
            return None
        if prompt_tokens < int(self.advertised_context * self.soft_watermark_ratio):
            return None
        if is_compaction_request(messages):
            return None

        leading, groups, _ = partition_compaction_messages(messages)
        group_count = min(
            len(groups) - self.keep_recent_groups, _compressible_group_count(groups),
        )
        if group_count < max(1, self.min_compressible_groups):
            return None
        covered = [message for group in groups[:group_count] for message in group]
        _, digest, size = next(_prefix_digests(covered, {len(covered)}))
        with self._lock:
            self._drop_expired_locked(self.clock())
            if digest in self._checkpoints or digest in self._pending or digest in self._inflight:
                return None
            prompt = build_background_summary_prompt(leading, covered)
            self._pending[digest] = PrewarmJob(
                digest, len(leading), len(covered), max(1, size // 4),
                prompt, compute_messages_digest(leading),
            )
            while len(self._pending) > self.max_pending:
                self._pending.popitem(last=False)
        return digest, len(leading), len(covered), deepcopy(prompt)

    def can_run_background_now(
        self,
        *,
        active_decode_sessions: int,
        prefilling_sessions: int = 0,
        pending_requests: int = 0,
        draining: bool = False,
    ) -> bool:
        return (
            not draining and pending_requests == 0 and prefilling_sessions == 0
            and active_decode_sessions <= self.max_active_for_background
        )

    def pop_next_prewarm_job(
        self,
        *,
        active_decode_sessions: int = 0,
        prefilling_sessions: int = 0,
        pending_requests: int = 0,
        draining: bool = False,
    ) -> Optional[PrewarmJob]:
        if not self.can_run_background_now(
            active_decode_sessions=active_decode_sessions,
            prefilling_sessions=prefilling_sessions,
            pending_requests=pending_requests,
            draining=draining,
        ):
            return None
        with self._lock:
            if not self._pending:
                return None
            digest, job = self._pending.popitem(last=False)
            self._inflight[digest] = job
            return job

    def complete_prewarm_job(
        self, digest: str, summary_text: str, *, summary_tokens: int,
    ) -> Optional[CompactedPrefixCheckpoint]:
        with self._lock:
            job = self._inflight.pop(digest, None)
            if job is None:
                return None
            now = self.clock()
            checkpoint = CompactedPrefixCheckpoint(
                digest, job.lead_count, job.covered_message_count, job.covered_tokens,
                summary_text, summary_tokens, now, now,
            )
            self._drop_expired_locked(now)
            self._checkpoints[digest] = (job.leading_digest, checkpoint)
            self._checkpoints.move_to_end(digest)
            while self._checkpoints and len(self._checkpoints) > self.max_cached_checkpoints:
                self._checkpoints.popitem(last=False)
            self._prewarms_completed += 1
            return checkpoint

    def fail_prewarm_job(self, digest: str) -> None:
        with self._lock:
            if self._inflight.pop(digest, None) is not None:
                self._prewarms_failed += 1

    async def run_next_prewarm_async(
        self,
        summarize_fn: Callable[[list[dict[str, Any]]], Awaitable[tuple[str, int]]],
        **load_kwargs: Any,
    ) -> Optional[CompactedPrefixCheckpoint]:
        job = self.pop_next_prewarm_job(**load_kwargs)
        if job is None:
            return None
        try:
            summary_text, summary_tokens = await summarize_fn(job.prompt_messages)
            return self.complete_prewarm_job(job.digest, summary_text, summary_tokens=summary_tokens)
        except (Exception, asyncio.CancelledError):
            self.fail_prewarm_job(job.digest)
            raise

    def accelerate_compaction_request(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        encode_fn: Optional[Callable[[Sequence[dict[str, Any]]], Sequence[int]]] = None,
        matched_tokens_fn: Optional[Callable[[Sequence[int]], int]] = None,
    ) -> CompactionAccelerationResult:
        """Replace only a matching prefix of a real compaction request.

        A checkpoint rewrite swaps the history for a summary, so none of the history already
        sitting in the engine's KV cache can be reused. With `encode_fn`, the rewrite is
        applied only when it lowers the tokens that still have to be prefilled: prompt tokens
        minus the leading tokens `matched_tokens_fn(tokens)` reports as already cached.
        Without `matched_tokens_fn` nothing is assumed cached and shorter wins.
        """
        original = messages if isinstance(messages, list) else list(messages)
        unchanged = CompactionAccelerationResult(
            original, False, None, len(original), len(original), 0,
        )
        if not is_compaction_request(messages):
            return unchanged

        leading, groups, tail = partition_compaction_messages(messages)
        middle = [message for group in groups for message in group]
        limit = _compressible_group_count(groups)
        boundaries = set(accumulate(len(group) for group in islice(groups, limit)))
        leading_digest = compute_messages_digest(leading)

        with self._lock:
            self._drop_expired_locked(self.clock())
            candidates = {
                digest: checkpoint
                for digest, (lead_digest, checkpoint) in self._checkpoints.items()
                if checkpoint.lead_count == len(leading)
                and lead_digest == leading_digest
                and checkpoint.covered_message_count in boundaries
                and (encode_fn is not None or checkpoint.tokens_saved >= self.min_tokens_to_save)
            }

        if candidates:
            counts = {checkpoint.covered_message_count for checkpoint in candidates.values()}
            matches = [
                candidates[digest] for count, digest, _ in _prefix_digests(middle, counts)
                if digest in candidates and candidates[digest].covered_message_count == count
            ]
            def prefill_cost(candidate: Sequence[dict[str, Any]]) -> int:
                tokens = encode_fn(candidate)
                cached = 0
                if matched_tokens_fn is not None:
                    cached = min(len(tokens), max(0, int(matched_tokens_fn(tokens))))
                return len(tokens) - cached

            original_tokens = None
            for checkpoint in reversed(matches):
                rewritten = [
                    *leading,
                    {"role": "user", "content": "[Conversation history checkpoint]"},
                    {
                        "role": "assistant",
                        "content": (
                            f"<PriorConversationSummary>\n{checkpoint.summary_text}\n"
                            "</PriorConversationSummary>"
                        ),
                    },
                    *middle[checkpoint.covered_message_count:],
                    *tail,
                ]
                saved = checkpoint.tokens_saved
                if encode_fn is not None:
                    if original_tokens is None:
                        original_tokens = prefill_cost(original)
                    saved = original_tokens - prefill_cost(rewritten)
                if saved <= 0 or saved < self.min_tokens_to_save:
                    continue

                digest = checkpoint.checkpoint_digest
                with self._lock:
                    now = self.clock()
                    self._drop_expired_locked(now)
                    current = self._checkpoints.get(digest)
                    if current is not None and current[0] == leading_digest:
                        cached = current[1]
                        self._checkpoints[digest] = (
                            leading_digest, replace(cached, last_access=now, hits=cached.hits + 1),
                        )
                        self._checkpoints.move_to_end(digest)
                    self._compactions_accelerated += 1
                    self._total_estimated_tokens_saved += saved
                return CompactionAccelerationResult(
                    rewritten, True, digest, len(original), len(rewritten), saved,
                )

        with self._lock:
            self._compactions_unmatched += 1
        return unchanged

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._drop_expired_locked(self.clock())
            return {
                "cached_checkpoints": len(self._checkpoints),
                "queued_jobs": len(self._pending),
                "inflight_jobs": len(self._inflight),
                "prewarms_completed": self._prewarms_completed,
                "prewarms_failed": self._prewarms_failed,
                "compactions_accelerated": self._compactions_accelerated,
                "compactions_unmatched": self._compactions_unmatched,
                "total_estimated_tokens_saved": self._total_estimated_tokens_saved,
            }


__all__ = [
    "CompactedPrefixCheckpoint",
    "CompactionAccelerationResult",
    "PrewarmJob",
    "ProactiveCompactionCoordinatorV3",
    "build_background_summary_prompt",
    "compute_messages_digest",
]
