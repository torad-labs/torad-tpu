"""Reuse completed Inkling 2 turns and tokenized tool bodies while tools run.

Use one coordinator per tokenizer. The serving caller schedules seed preparation and
consumes prewarm candidates; this module neither executes tools nor touches device KV.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
import hashlib
import json
import threading
import time
from typing import Any

from models.inkling2_small.serving.chat_format import (
    CONTENT_TEXT,
    END_MESSAGE,
    INKLING2_ROLE_TOKEN,
)


@dataclass(frozen=True)
class TurnContinuationSeed:
    seed_key: str
    tenant_id: str
    base_turn_messages_count: int
    expected_tool_call_ids: tuple[str, ...]
    prefix_tokens: tuple[int, ...]
    created_at: float
    prewarmed_in_kv: bool = False


class ToolResultTokenMemoV3:
    """Tenant-local body reuse for one tokenizer, with packed uint32 cache storage."""

    def __init__(
        self,
        *,
        min_memo_chars: int = 512,
        max_entries: int = 2048,
        max_token_budget: int = 4_000_000,
    ) -> None:
        self.min_memo_chars = max(0, min_memo_chars)
        self.max_entries = max(0, max_entries)
        self.max_token_budget = max(0, max_token_budget)
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, bytes], array] = OrderedDict()
        self._pending: dict[tuple[str, bytes], Future[tuple[int, ...]]] = {}
        self._cached_tokens = 0
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0
        self.evictions = 0

    def encode_tool_body(
        self, tenant_id: str, text: str, encode_fn: Callable[[str], Sequence[int]],
    ) -> tuple[int, ...]:
        """Encode a tool body without framing. Short bodies do not enter the memo."""
        if len(text) < self.min_memo_chars:
            return tuple(encode_fn(text))
        key = (tenant_id, hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest())
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                self.tokens_saved += len(hit)
            else:
                pending = self._pending.get(key)
                owner = pending is None
                if owner:
                    pending = self._pending[key] = Future()
                    self.misses += 1
        if hit is not None:
            return tuple(hit)
        if not owner:
            tokens = pending.result()
            with self._lock:
                self.hits += 1
                self.tokens_saved += len(tokens)
            return tokens

        try:
            tokens = tuple(encode_fn(text))
            packed = (
                array("I", tokens)
                if self.max_entries and len(tokens) <= self.max_token_budget else None
            )
        except BaseException as exc:
            with self._lock:
                self._pending.pop(key)
                pending.set_exception(exc)
            raise
        with self._lock:
            if packed is not None:
                self._entries[key] = packed
                self._cached_tokens += len(packed)
                while (len(self._entries) > self.max_entries
                       or self._cached_tokens > self.max_token_budget):
                    _, evicted = self._entries.popitem(last=False)
                    self._cached_tokens -= len(evicted)
                    self.evictions += 1
            self._pending.pop(key)
            pending.set_result(tokens)
        return tokens

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "tokens_saved": self.tokens_saved,
                "evictions": self.evictions,
            }


def _json_bytes(value: Any, *, sort_keys: bool = False) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys).encode("utf-8")


def _prefix_keys(
    tenant_id: str,
    messages: Sequence[Mapping[str, Any]],
    lengths: set[int],
    tools: Sequence[Mapping[str, Any]] | None,
    reasoning_effort: Any,
) -> Iterator[tuple[int, str]]:
    """Hash the canonical tuple for each needed prefix in one pass."""
    if not lengths:
        return
    tools_digest = hashlib.sha256(_json_bytes([dict(t) for t in tools or ()], sort_keys=True)).hexdigest()
    ending = b"]," + _json_bytes(tools_digest) + b"," + _json_bytes(reasoning_effort) + b"]"
    running = hashlib.sha256(b"[" + _json_bytes(tenant_id) + b",[")
    last = max(lengths)
    for length, message in enumerate(messages, 1):
        if length > 1:
            running.update(b",")
        # The envelope's order is irrelevant, but the renderer preserves nested
        # argument order. Sorting every dict could alias different rendered prefixes.
        running.update(_json_bytes(dict(sorted(message.items()))))
        if length in lengths:
            digest = running.copy()
            digest.update(ending)
            yield length, digest.hexdigest()
        if length == last:
            return


def _tool_names(messages: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    names: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or ():
                if isinstance(call, dict) and call.get("id"):
                    function = call.get("function") or {}
                    if function.get("name"):
                        names[str(call["id"])] = str(function["name"])
    return names


def _renames_prior_tools(
    prior_messages: Sequence[Mapping[str, Any]], appended_names: Mapping[str, str],
) -> bool:
    # The full renderer indexes names across the entire transcript. A later call
    # with a repeated ID can change the rendering of an earlier unnamed result.
    affected = {
        str(msg.get("tool_call_id", ""))
        for msg in prior_messages if msg.get("role") == "tool" and not msg.get("name")
    } & appended_names.keys() if appended_names else set()
    if not affected:
        return False
    prior_names = _tool_names(prior_messages)
    return any(prior_names.get(call_id) != appended_names[call_id] for call_id in affected)


class SpeculativeTurnPrefetchCoordinatorV3:
    """Prepare exact assistant prefixes and hand the longest queued one to an idle caller."""

    def __init__(
        self,
        *,
        max_seeds: int = 256,
        seed_ttl_s: float = 1800.0,
        max_prewarm_queue: int = 64,
        max_active_for_prewarm: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_seeds = max(0, max_seeds)
        self.seed_ttl_s = seed_ttl_s
        self.max_prewarm_queue = max(0, max_prewarm_queue)
        self.max_active_for_prewarm = max_active_for_prewarm
        self._clock = clock
        self._lock = threading.RLock()
        self._seeds: OrderedDict[str, TurnContinuationSeed] = OrderedDict()
        self._queue: dict[str, int] = {}
        self.tool_memo = ToolResultTokenMemoV3()
        self._seeds_created = 0
        self._fast_assembly_hits = 0
        self._fast_assembly_misses = 0
        self._seed_tokens_reused = 0
        self._kv_prewarms_completed = 0

    def _purge_expired(self, now: float) -> None:
        for key, seed in tuple(self._seeds.items()):
            if now - seed.created_at >= self.seed_ttl_s:
                self._seeds.pop(key)
                self._queue.pop(key, None)

    def prepare_continuation_seed(
        self,
        tenant_id: str,
        prior_messages: Sequence[Mapping[str, Any]],
        assistant_message: Mapping[str, Any],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        reasoning_effort: Any = None,
        render_and_encode_fn: Callable[..., Sequence[int]],
        prior_prompt_tokens: Sequence[int] | None = None,
        assistant_generated_tokens: Sequence[int] | None = None,
    ) -> TurnContinuationSeed:
        """Record tokens through the assistant's end-sampling token, not a guessed tool header.

        Both token slices, when supplied, must match the canonical rendered prompt.
        The client can change the next tool name or tool result order, so its header
        is emitted only when assembling that next request.
        """
        messages = [*prior_messages, dict(assistant_message)]
        count = len(messages)
        _, key = next(_prefix_keys(tenant_id, messages, {count}, tools, reasoning_effort))
        calls = assistant_message.get("tool_calls") or ()
        if (prior_prompt_tokens is not None and assistant_generated_tokens is not None
                and not _renames_prior_tools(prior_messages, _tool_names(messages[-1:]))):
            prefix_tokens = tuple(prior_prompt_tokens) + tuple(assistant_generated_tokens)
        else:
            prefix_tokens = tuple(render_and_encode_fn(messages, tools=tools, reasoning_effort=reasoning_effort))

        with self._lock:
            now = self._clock()
            self._purge_expired(now)
            old = self._seeds.get(key)
            seed = TurnContinuationSeed(
                key, tenant_id, count,
                tuple(str(call["id"]) for call in calls if isinstance(call, dict) and call.get("id")),
                prefix_tokens, now, old is not None and old.prewarmed_in_kv,
            )
            self._seeds_created += 1
            self._seeds[key] = seed
            self._seeds.move_to_end(key)
            if len(self._seeds) > self.max_seeds:
                evicted, _ = self._seeds.popitem(last=False)
                self._queue.pop(evicted, None)
            if calls and old is None and key in self._seeds:
                self._queue[key] = len(prefix_tokens)
                if len(self._queue) > self.max_prewarm_queue:
                    # Drop the newest of the shortest candidates; pop the oldest on ties.
                    shortest = min(reversed(self._queue), key=self._queue.__getitem__)
                    self._queue.pop(shortest)
            return seed

    def try_fast_assemble_next_turn(
        self,
        tenant_id: str,
        incoming_messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        reasoning_effort: Any = None,
        encode_suffix_fn: Callable[[Sequence[Mapping[str, Any]]], Sequence[int]],
        encode_text_fn: Callable[[str], Sequence[int]] | None = None,
    ) -> tuple[list[int], TurnContinuationSeed] | None:
        """Splice the longest live prefix with a context-aware suffix.

        The suffix encoder uses the request's tool-name context, omitting its
        initial tool declarations and thinking-effort directive. The optional
        text encoder must recognize Inkling's atomic control tokens and disable
        automatic BOS/EOS insertion.
        """
        lengths = {
            i for i, message in enumerate(incoming_messages, 1)
            if i < len(incoming_messages) and message.get("role") == "assistant"
        }
        keys = list(_prefix_keys(tenant_id, incoming_messages, lengths, tools, reasoning_effort))
        with self._lock:
            self._purge_expired(self._clock())
            candidates = [(n, self._seeds[key]) for n, key in reversed(keys) if key in self._seeds]
        for count, seed in candidates:
            delta = incoming_messages[count:]
            if not _renames_prior_tools(incoming_messages[:count], _tool_names(delta)):
                break
        else:
            with self._lock:
                self._fast_assembly_misses += 1
            return None

        result = list(seed.prefix_tokens)
        if (encode_text_fn is not None and len(delta) == 1 and delta[0].get("role") == "tool"
                and isinstance(delta[0].get("content"), str)):
            message = delta[0]
            name = message.get("name") or _tool_names(incoming_messages).get(str(message.get("tool_call_id", "")), "")
            result.extend(encode_text_fn(f"{INKLING2_ROLE_TOKEN['tool']}{name}{CONTENT_TEXT}"))
            result.extend(self.tool_memo.encode_tool_body(tenant_id, message["content"], encode_text_fn))
            result.extend(encode_text_fn(END_MESSAGE))
        else:
            result.extend(encode_suffix_fn(delta))

        with self._lock:
            if seed.seed_key in self._seeds:
                self._seeds.move_to_end(seed.seed_key)
            self._fast_assembly_hits += 1
            self._seed_tokens_reused += len(seed.prefix_tokens)
        return result, seed

    def can_prewarm_now(
        self,
        *,
        active_decode_sessions: int,
        prefilling_sessions: int,
        pending_requests: int,
        draining: bool = False,
    ) -> bool:
        return (
            active_decode_sessions <= self.max_active_for_prewarm
            and prefilling_sessions == 0
            and pending_requests == 0
            and not draining
        )

    def pop_next_kv_prewarm(
        self,
        *,
        active_decode_sessions: int,
        prefilling_sessions: int,
        pending_requests: int,
        draining: bool = False,
    ) -> TurnContinuationSeed | None:
        if not self.can_prewarm_now(active_decode_sessions=active_decode_sessions,
                                    prefilling_sessions=prefilling_sessions,
                                    pending_requests=pending_requests, draining=draining):
            return None
        with self._lock:
            self._purge_expired(self._clock())
            if not self._queue:
                return None
            key = max(self._queue, key=self._queue.__getitem__)
            self._queue.pop(key)
            return self._seeds[key]

    def mark_seed_prewarmed(self, seed_key: str) -> None:
        with self._lock:
            self._purge_expired(self._clock())
            seed = self._seeds.get(seed_key)
            if seed is not None and not seed.prewarmed_in_kv:
                self._seeds[seed_key] = replace(seed, prewarmed_in_kv=True)
                self._queue.pop(seed_key, None)
                self._kv_prewarms_completed += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "seeds_created": self._seeds_created,
                "fast_assembly_hits": self._fast_assembly_hits,
                "fast_assembly_misses": self._fast_assembly_misses,
                "seed_tokens_reused": self._seed_tokens_reused,
                "kv_prewarms_completed": self._kv_prewarms_completed,
                "tool_memo": self.tool_memo.stats(),
            }
