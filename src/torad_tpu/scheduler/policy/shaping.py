# cython: annotation_typing=False
"""Priority dispatch, Autellix session-lineage fairness, and tenant admission for a shared TPU slice.

The scheduler supplies allocator snapshots and reports actual token usage. Pop
claims a slot and the estimated prompt pages until the allocator confirms start;
decode growth and cache misses still require the allocator's own page checks.

Security, concurrency caps, and queue quotas remain strictly keyed on
`verified_tenant_id`, while VTC virtual-time / cumulative-service scheduling
isolates individual sessions within a tenant via deterministic bounded-LRU
`(verified_tenant_id, session_lineage_id)` keys.
"""

from __future__ import annotations

from array import array
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import math
import threading
import time
from typing import Any, Callable, Literal, Optional


QoSTier = Literal["interactive", "standard", "background"]
DEFAULT_TIER_WEIGHTS: Mapping[QoSTier, float] = {
    "interactive": 4.0,
    "standard": 2.0,
    "background": 1.0,
}
_DEFAULT_ACTIVE_PER_TIER = {"interactive": 32, "standard": 20, "background": 10}
_TIER_PRIORITY = {"interactive": 1, "standard": 2, "background": 3}
_PRIORITY_ALIASES: dict[str, QoSTier] = {
    "interactive": "interactive",
    "high": "interactive",
    "lead": "interactive",
    "foreground": "interactive",
    "background": "background",
    "batch": "background",
    "low": "background",
    "subagent_bulk": "background",
}

UNCACHED_PREFILL_WEIGHT = 1.0
CACHED_PREFILL_WEIGHT = 0.05
DECODE_WEIGHT = 4.0

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE as DEFAULT_LINEAGE_PAGE_SIZE
DEFAULT_LINEAGE_PREFIX_PAGES = 2
DEFAULT_MAX_LINEAGE_CACHE_ENTRIES = 4096
_MAX_MESSAGE_FINGERPRINT_CHARS = 4096
_LINEAGE_SEP = "::"


def _folded_keys(values: Any) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        return {}
    return {key.casefold(): value for key, value in values.items() if isinstance(key, str)}


def _first_text(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize_tenant(verified_tenant_id: Optional[str]) -> str:
    if isinstance(verified_tenant_id, str):
        stripped = verified_tenant_id.strip()
        if stripped:
            return stripped
    return "default"


def _digest_parts(kind: str, tenant: str, payload: bytes) -> str:
    """Domain-separated BLAKE2b digest that can never collide across tenants."""
    tenant_bytes = tenant.encode("utf-8", errors="replace")
    kind_bytes = kind.encode("ascii", errors="replace")
    hasher = hashlib.blake2b(digest_size=12)
    hasher.update(str(len(kind_bytes)).encode("ascii"))
    hasher.update(b":")
    hasher.update(kind_bytes)
    hasher.update(b"|")
    hasher.update(str(len(tenant_bytes)).encode("ascii"))
    hasher.update(b":")
    hasher.update(tenant_bytes)
    hasher.update(b"|")
    hasher.update(payload)
    return hasher.hexdigest()


def extract_session_hint(
    headers: Optional[Mapping[str, str]] = None,
    body: Optional[Mapping[str, Any]] = None,
) -> str:
    """Extract explicit session / prompt-cache / conversation hint from headers or body."""
    http = _folded_keys(headers)
    data = _folded_keys(body)
    meta = _folded_keys(data.get("metadata"))
    conv = data.get("conversation")
    conv_id = conv.get("id") if isinstance(conv, Mapping) else conv
    return _first_text(
        http.get("x-torad-session-id"),
        http.get("x-session-id"),
        http.get("x-prompt-cache-key"),
        http.get("x-conversation-id"),
        data.get("prompt_cache_key"),
        data.get("session_id"),
        data.get("conversation_id"),
        conv_id,
        data.get("previous_response_id"),
        meta.get("prompt_cache_key"),
        meta.get("session_id"),
        meta.get("conversation_id"),
        meta.get("previous_response_id"),
    )


def _extract_content_text(content: Any, limit: int) -> str:
    if isinstance(content, str):
        return content[:limit]
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        remaining = limit
        for part in content:
            if remaining <= 0:
                break
            if isinstance(part, str):
                chunk = part[:remaining]
            elif isinstance(part, Mapping):
                raw = (
                    part.get("text")
                    or part.get("input_text")
                    or part.get("content")
                    or part.get("name")
                    or ""
                )
                chunk = raw[:remaining] if isinstance(raw, str) else ""
            else:
                chunk = ""
            if chunk:
                parts.append(chunk)
                remaining -= len(chunk)
        return "\n".join(parts)[:limit]
    return ""


def _extract_first_non_system_message(body: Optional[Mapping[str, Any]]) -> str:
    """Extract the first non-system turn text to distinguish sessions sharing a system prompt."""
    if not isinstance(body, Mapping):
        return ""
    messages = body.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes, bytearray)):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "")).strip().casefold()
            if role in ("system", "developer"):
                continue
            text = _extract_content_text(msg.get("content"), _MAX_MESSAGE_FINGERPRINT_CHARS).strip()
            if text:
                return f"{role}:{text}"
    raw_input = body.get("input")
    if isinstance(raw_input, str) and raw_input.strip():
        return f"input:{raw_input.strip()[:_MAX_MESSAGE_FINGERPRINT_CHARS]}"
    if isinstance(raw_input, Sequence) and not isinstance(raw_input, (bytes, bytearray)):
        for item in raw_input:
            if isinstance(item, str) and item.strip():
                return f"input:{item.strip()[:_MAX_MESSAGE_FINGERPRINT_CHARS]}"
            if isinstance(item, Mapping):
                role = str(item.get("role", "user")).strip().casefold()
                if role in ("system", "developer"):
                    continue
                text = _extract_content_text(item.get("content"), _MAX_MESSAGE_FINGERPRINT_CHARS).strip()
                if text:
                    return f"{role}:{text}"
    return ""


def _serialize_token_slice(tokens: Sequence[int], start: int, end: int) -> bytes:
    chunk = tokens[start:end]
    try:
        return array("q", chunk).tobytes()
    except (TypeError, OverflowError):
        buf = bytearray()
        for tok in chunk:
            ival = int(tok)
            buf.extend(ival.to_bytes(8, "little", signed=True))
        return bytes(buf)


def _find_token_index(tokens: Sequence[int], target: int, start: int = 0, end: Optional[int] = None) -> int:
    limit = len(tokens) if end is None else min(len(tokens), end)
    if isinstance(tokens, (list, tuple)):
        try:
            return tokens.index(target, start, limit)
        except ValueError:
            return -1
    for idx in range(start, limit):
        if int(tokens[idx]) == target:
            return idx
    return -1


def compute_jains_fairness_index(values: Sequence[float]) -> float:
    """Compute Jain's fairness index over positive rates/service values (1.0 if <= 1 entry)."""
    positives = [float(v) for v in values if math.isfinite(v) and v > 0.0]
    n = len(positives)
    if n <= 1:
        return 1.0
    total = sum(positives)
    sq_sum = sum(v * v for v in positives)
    if sq_sum <= 0.0:
        return 1.0
    return max(0.0, min(1.0, (total * total) / (n * sq_sum)))


class SessionLineageResolverV3:
    """Deterministic bounded-LRU Autellix session-lineage resolver scoped per verified tenant.

    Never mixes state across `verified_tenant_id`. Within a tenant, maps requests
    belonging to the same conversation / agent session to a stable lineage key
    using explicit session headers/fields first, then the first non-system
    divergence window (up to 2 KV pages by default).
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_LINEAGE_CACHE_ENTRIES,
        page_size: int = DEFAULT_LINEAGE_PAGE_SIZE,
        prefix_pages: int = DEFAULT_LINEAGE_PREFIX_PAGES,
    ) -> None:
        if max_entries < 1 or page_size < 1 or prefix_pages < 1:
            raise ValueError("lineage cache capacity, page_size, and prefix_pages must be positive")
        self._max_entries = int(max_entries)
        self._page_size = int(page_size)
        self._prefix_pages = int(prefix_pages)
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _lru_get_or_put(self, cache_key: tuple[str, str, str], factory: Callable[[], str]) -> str:
        with self._lock:
            existing = self._cache.get(cache_key)
            if existing is not None:
                self._cache.move_to_end(cache_key)
                self._hits += 1
                return existing
        value = factory()
        with self._lock:
            existing = self._cache.get(cache_key)
            if existing is not None:
                self._cache.move_to_end(cache_key)
                self._hits += 1
                return existing
            self._misses += 1
            self._cache[cache_key] = value
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
                self._evictions += 1
            return value

    def derive_key(
        self,
        verified_tenant_id: str,
        session_hint: Optional[str] = None,
        prompt_tokens: Optional[Sequence[int]] = None,
        *,
        headers: Optional[Mapping[str, str]] = None,
        body: Optional[Mapping[str, Any]] = None,
        system_prefix_tokens: int = 0,
        user_turn_token_id: Optional[int] = None,
        end_message_token_id: Optional[int] = None,
        page_size: Optional[int] = None,
        prefix_pages: Optional[int] = None,
    ) -> str:
        """Derive a tenant-isolated deterministic session lineage key."""
        tenant = _normalize_tenant(verified_tenant_id)
        hint = _first_text(session_hint, extract_session_hint(headers, body))
        if hint:
            # Preserve an already-derived key belonging to this exact tenant;
            # any foreign-tenant prefix is re-hashed under `tenant` so cross-tenant
            # spoofing is impossible.
            prefix = f"{tenant}{_LINEAGE_SEP}"
            if hint.startswith(prefix) and len(hint) > len(prefix):
                return self._lru_get_or_put((tenant, "pre", hint), lambda: hint)
            return self._lru_get_or_put(
                (tenant, "hint", hint),
                lambda: f"{tenant}{_LINEAGE_SEP}sess:{_digest_parts('hint', tenant, hint.encode('utf-8', errors='replace'))}",
            )

        eff_page = self._page_size if page_size is None else max(1, int(page_size))
        eff_pages = self._prefix_pages if prefix_pages is None else max(1, int(prefix_pages))
        window_len = eff_page * eff_pages

        has_tokens = prompt_tokens is not None and len(prompt_tokens) > 0
        explicit_offset = int(system_prefix_tokens) > 0 or user_turn_token_id is not None

        if has_tokens and explicit_offset:
            assert prompt_tokens is not None
            n_toks = len(prompt_tokens)
            if int(system_prefix_tokens) > 0:
                start = min(int(system_prefix_tokens), n_toks)
                if start >= n_toks:
                    start = max(0, n_toks - window_len)
            else:
                assert user_turn_token_id is not None
                idx = _find_token_index(prompt_tokens, int(user_turn_token_id))
                start = idx if idx >= 0 else 0
            end = min(n_toks, start + window_len)
            if end_message_token_id is not None and end > start + 1:
                end_idx = _find_token_index(prompt_tokens, int(end_message_token_id), start + 1, end)
                if end_idx > start:
                    end = end_idx + 1
            raw = _serialize_token_slice(prompt_tokens, start, end)
            digest = _digest_parts("pfx", tenant, raw)
            return self._lru_get_or_put(
                (tenant, "pfx", digest),
                lambda: f"{tenant}{_LINEAGE_SEP}pfx:{digest}",
            )

        msg_fp = _extract_first_non_system_message(body)
        if msg_fp:
            digest = _digest_parts("msg", tenant, msg_fp.encode("utf-8", errors="replace"))
            return self._lru_get_or_put(
                (tenant, "msg", digest),
                lambda: f"{tenant}{_LINEAGE_SEP}msg:{digest}",
            )

        if has_tokens:
            assert prompt_tokens is not None
            end = min(len(prompt_tokens), window_len)
            raw = _serialize_token_slice(prompt_tokens, 0, end)
            digest = _digest_parts("pfx", tenant, raw)
            return self._lru_get_or_put(
                (tenant, "pfx", digest),
                lambda: f"{tenant}{_LINEAGE_SEP}pfx:{digest}",
            )

        return f"{tenant}{_LINEAGE_SEP}default"

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._cache),
                "max_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }


_DEFAULT_LINEAGE_RESOLVER = SessionLineageResolverV3()


def derive_session_lineage_key(
    verified_tenant_id: str,
    session_hint: Optional[str] = None,
    prompt_tokens: Optional[Sequence[int]] = None,
    *,
    headers: Optional[Mapping[str, str]] = None,
    body: Optional[Mapping[str, Any]] = None,
    system_prefix_tokens: int = 0,
    user_turn_token_id: Optional[int] = None,
    end_message_token_id: Optional[int] = None,
    page_size: int = DEFAULT_LINEAGE_PAGE_SIZE,
    prefix_pages: int = DEFAULT_LINEAGE_PREFIX_PAGES,
) -> str:
    """Derive a deterministic bounded-LRU session lineage key strictly scoped to `verified_tenant_id`."""
    return _DEFAULT_LINEAGE_RESOLVER.derive_key(
        verified_tenant_id,
        session_hint=session_hint,
        prompt_tokens=prompt_tokens,
        headers=headers,
        body=body,
        system_prefix_tokens=system_prefix_tokens,
        user_turn_token_id=user_turn_token_id,
        end_message_token_id=end_message_token_id,
        page_size=page_size,
        prefix_pages=prefix_pages,
    )


def split_session_lineage_key(lineage_key: str) -> tuple[str, str]:
    """Split a derived lineage key into `(verified_tenant_id, session_lineage_id)`."""
    if isinstance(lineage_key, str) and _LINEAGE_SEP in lineage_key:
        tenant, lineage = lineage_key.split(_LINEAGE_SEP, 1)
        return _normalize_tenant(tenant), (lineage or "default")
    return _normalize_tenant(lineage_key), "default"


def classify_qos_tier(
    headers: Optional[Mapping[str, str]] = None,
    body: Optional[Mapping[str, Any]] = None,
) -> tuple[str, QoSTier]:
    """Read QoS hints, preferring headers to body fields.

    Tenant IDs are opaque and retain their case. These fields are hints, not
    authentication: enforce tenant identity and allowed tiers at the API boundary.
    """
    http = _folded_keys(headers)
    data = _folded_keys(body)
    meta = _folded_keys(data.get("metadata"))
    tenant = _first_text(http.get("x-tenant-id"), data.get("user"), meta.get("user_id"))
    priority = _first_text(
        http.get("x-torad-priority"), http.get("x-qos-tier"),
        meta.get("priority"), meta.get("qos_tier"), data.get("service_tier"),
    )
    return tenant or "default", _PRIORITY_ALIASES.get(priority.casefold(), "standard")


def classify_qos_and_lineage(
    headers: Optional[Mapping[str, str]] = None,
    body: Optional[Mapping[str, Any]] = None,
    *,
    prompt_tokens: Optional[Sequence[int]] = None,
    system_prefix_tokens: int = 0,
    user_turn_token_id: Optional[int] = None,
    end_message_token_id: Optional[int] = None,
) -> tuple[str, QoSTier, str]:
    """Classify `(verified_tenant_id, qos_tier, session_lineage_key)` in one pass."""
    tenant, tier = classify_qos_tier(headers, body)
    lineage = derive_session_lineage_key(
        tenant,
        prompt_tokens=prompt_tokens,
        headers=headers,
        body=body,
        system_prefix_tokens=system_prefix_tokens,
        user_turn_token_id=user_turn_token_id,
        end_message_token_id=end_message_token_id,
    )
    return tenant, tier, lineage


@dataclass(frozen=True)
class AdmissionGateVerdict:
    admit_to_queue: bool
    can_start_immediately: bool
    reason: str
    retry_after_s: float = 0.0
    qos_tier: QoSTier = "standard"
    tenant_id: str = "default"
    session_lineage_id: str = ""


@dataclass
class QueuedQoSTicket:
    request_id: str
    tenant_id: str
    qos_tier: QoSTier
    prompt_tokens: int
    estimated_cached_tokens: int
    enqueued_at: float
    virtual_finish_tag: float
    payload: Any = None
    session_lineage_id: str = ""


class QueueFullError(OverflowError):
    """Atomic enqueue rejection carrying the same 429 verdict as check_arrival."""

    def __init__(self, verdict: AdmissionGateVerdict) -> None:
        super().__init__(verdict.reason)
        self.verdict = verdict


class TenantQoSShaperV3:
    """Work-conserving QoS queue within slot, page, and per-tenant limits.

    Queueing and dispatch are atomic, including under concurrent producers.
    Quota/concurrency limits are strictly keyed on `verified_tenant_id`, while
    VTC cumulative service (`_service`) is tracked per bounded-LRU
    `(verified_tenant_id, session_lineage_id)` so interactive foreground chats
    under `"default"` jump ahead of chatty background agent swarms.
    """

    def __init__(
        self,
        *,
        max_slots: int = 32,
        total_kv_pages: int = 3648,
        page_size: int = 1024,
        interactive_slot_reserve: int = 4,
        interactive_page_reserve_ratio: float = 0.12,
        max_active_per_tier: Optional[Mapping[str, int]] = None,
        max_active_per_background_tenant: int = 8,
        max_active_per_standard_tenant: int = 16,
        max_queued_per_tenant: int = 24,
        max_global_queued: int = 128,
        decay_half_life_s: float = 30.0,
        starvation_boost_after_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        retry_work_per_second: float = 2_000.0,
        max_tracked_lineages: int = DEFAULT_MAX_LINEAGE_CACHE_ENTRIES,
    ) -> None:
        if min(max_slots, total_kv_pages, page_size) < 1:
            raise ValueError("slot and page capacity must be positive")
        if interactive_slot_reserve < 0 or not 0 <= interactive_page_reserve_ratio <= 1:
            raise ValueError("invalid interactive headroom")
        self.max_slots = max_slots
        self.total_kv_pages = total_kv_pages
        self.page_size = page_size
        self.interactive_slot_reserve = min(max_slots, interactive_slot_reserve)
        self.interactive_page_reserve = math.ceil(total_kv_pages * interactive_page_reserve_ratio)
        tier_caps = {**_DEFAULT_ACTIVE_PER_TIER, **(max_active_per_tier or {})}
        # These are ceilings on a tenant, not a ceiling on fleet-wide background use.
        self._tenant_caps = {
            "interactive": tier_caps["interactive"],
            "standard": min(tier_caps["standard"], max_active_per_standard_tenant),
            "background": min(tier_caps["background"], max_active_per_background_tenant),
        }
        if min(*self._tenant_caps.values(), max_queued_per_tenant, max_global_queued) < 0:
            raise ValueError("tenant and queue limits must be nonnegative")
        if not math.isfinite(decay_half_life_s) or decay_half_life_s <= 0:
            raise ValueError("decay half-life must be finite and positive")
        if not math.isfinite(starvation_boost_after_s) or starvation_boost_after_s < 0:
            raise ValueError("starvation boost time must be finite and nonnegative")
        if not math.isfinite(retry_work_per_second) or retry_work_per_second <= 0:
            raise ValueError("retry work rate must be finite and positive")
        if max_tracked_lineages < 1:
            raise ValueError("max_tracked_lineages must be positive")
        self.max_queued_per_tenant = max_queued_per_tenant
        self.max_global_queued = max_global_queued
        self.decay_half_life_s = decay_half_life_s
        self.starvation_boost_after_s = starvation_boost_after_s
        # Rough cold-prefill budget: ~1/4 of the measured 8.5k tokens/s on v5p-8.
        self._retry_work_per_second = retry_work_per_second
        self._clock = clock
        self._max_tracked_lineages = int(max_tracked_lineages)
        self._lineage_resolver = SessionLineageResolverV3(
            max_entries=self._max_tracked_lineages,
            page_size=self.page_size,
        )

        self._lock = threading.RLock()
        self._queued: dict[str, QueuedQoSTicket] = {}
        self._queued_by_tenant: Counter[str] = Counter()
        self._active: dict[str, tuple[str, QoSTier]] = {}
        self._active_by_tenant: Counter[str] = Counter()
        self._active_lineage: dict[str, str] = {}
        self._active_by_lineage: Counter[str] = Counter()
        self._claimed_pages: dict[str, int] = {}
        # (last update, measured normalized service, estimated dispatch frontier)
        # keyed by bounded-LRU tenant-isolated session lineage key.
        self._service: OrderedDict[str, tuple[float, float, float]] = OrderedDict()
        self._headroom_holds = 0
        self._rejections_429 = 0
        self._total_weighted_virtual_tokens_served = 0.0

    def _resolve_lineage(
        self,
        tenant_id: str,
        *,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        headers: Optional[Mapping[str, str]] = None,
        body: Optional[Mapping[str, Any]] = None,
        system_prefix_tokens: int = 0,
        user_turn_token_id: Optional[int] = None,
        end_message_token_id: Optional[int] = None,
    ) -> str:
        explicit = _first_text(session_lineage_id, session_hint)
        if explicit or prompt_token_ids or headers is not None or body is not None:
            return self._lineage_resolver.derive_key(
                tenant_id,
                session_hint=explicit or None,
                prompt_tokens=prompt_token_ids,
                headers=headers,
                body=body,
                system_prefix_tokens=system_prefix_tokens,
                user_turn_token_id=user_turn_token_id,
                end_message_token_id=end_message_token_id,
            )
        return f"{_normalize_tenant(tenant_id)}{_LINEAGE_SEP}default"

    @staticmethod
    def _token_counts(prompt: int, cached: int) -> tuple[int, int]:
        prompt = max(0, prompt)
        return prompt, min(prompt, max(0, cached))

    @staticmethod
    def _prefill_cost(prompt: int, cached: int) -> float:
        return (prompt - cached) * UNCACHED_PREFILL_WEIGHT + cached * CACHED_PREFILL_WEIGHT

    def _pages_needed(self, prompt: int, cached: int) -> int:
        if prompt == cached:
            return 0
        # Only whole cached pages are reusable when appending a suffix: a
        # shared partial tail can require a private copy before the append.
        return (prompt + self.page_size - 1) // self.page_size - cached // self.page_size

    def _available(self, active_slots_used: int, free_kv_pages: int) -> tuple[int, int]:
        used = max(len(self._active), active_slots_used + len(self._claimed_pages))
        return self.max_slots - used, free_kv_pages - sum(self._claimed_pages.values())

    def _start_reason(
        self, tenant_id: str, qos_tier: QoSTier, slots: int, pages: int, needed: int,
    ) -> str:
        if qos_tier != "interactive" and (
            slots - 1 < self.interactive_slot_reserve
            or pages - needed < self.interactive_page_reserve
        ):
            return "reserved_headroom_hold"
        if self._active_by_tenant[tenant_id] >= self._tenant_caps[qos_tier]:
            return "tenant_concurrency_cap"
        return "ok" if slots >= 1 and pages >= needed else "capacity_hold"

    def _queue_rejection(
        self, tenant_id: str, qos_tier: QoSTier, lineage_key: str = ""
    ) -> Optional[AdmissionGateVerdict]:
        if len(self._queued) >= self.max_global_queued:
            reason = "global_queue_overflow"
        elif qos_tier != "interactive" and self._queued_by_tenant[tenant_id] >= self.max_queued_per_tenant:
            reason = "tenant_queue_overflow"
        else:
            return None
        work = sum(
            self._prefill_cost(ticket.prompt_tokens, ticket.estimated_cached_tokens)
            for ticket in self._queued.values()
            if reason == "global_queue_overflow" or ticket.tenant_id == tenant_id
        )
        self._rejections_429 += 1
        return AdmissionGateVerdict(
            False, False, reason, max(1.0, work / self._retry_work_per_second),
            qos_tier, tenant_id, lineage_key,
        )

    def check_arrival(
        self,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        prompt_tokens: int,
        estimated_cached_tokens: int = 0,
        active_slots_used: int,
        free_kv_pages: int,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        headers: Optional[Mapping[str, str]] = None,
        body: Optional[Mapping[str, Any]] = None,
        system_prefix_tokens: int = 0,
    ) -> AdmissionGateVerdict:
        """Return a 429 verdict or indicate whether the request fits right now."""
        lineage = self._resolve_lineage(
            tenant_id,
            session_lineage_id=session_lineage_id,
            session_hint=session_hint,
            prompt_token_ids=prompt_token_ids,
            headers=headers,
            body=body,
            system_prefix_tokens=system_prefix_tokens,
        )
        with self._lock:
            rejection = self._queue_rejection(tenant_id, qos_tier, lineage)
            if rejection is not None:
                return rejection
            prompt, cached = self._token_counts(prompt_tokens, estimated_cached_tokens)
            slots, pages = self._available(active_slots_used, free_kv_pages)
            reason = self._start_reason(tenant_id, qos_tier, slots, pages, self._pages_needed(prompt, cached))
            if reason == "reserved_headroom_hold":
                self._headroom_holds += 1
            # Interactive work can run into physical exhaustion without a QoS hold.
            return AdmissionGateVerdict(
                True, reason == "ok", "ok" if reason == "capacity_hold" else reason,
                qos_tier=qos_tier, tenant_id=tenant_id, session_lineage_id=lineage,
            )

    def _decayed_service(self, lineage_key: str, now: float) -> tuple[float, float]:
        last, measured, estimated = self._service.get(lineage_key, (now, 0.0, 0.0))
        age = max(0.0, now - last)
        if age >= 32 * self.decay_half_life_s:
            return 0.0, 0.0
        decay = 2.0 ** (-age / self.decay_half_life_s)
        return measured * decay, estimated * decay

    def _record_service(self, lineage_key: str, now: float, measured: float, estimated: float) -> None:
        # Forget history below 2**-32 of its original value, even for sessions
        # that never return, and enforce bounded-LRU capacity.
        while self._service:
            oldest = next(iter(self._service))
            if now - self._service[oldest][0] < 32 * self.decay_half_life_s:
                break
            self._service.popitem(last=False)
        self._service[lineage_key] = (now, measured, estimated)
        self._service.move_to_end(lineage_key)
        while len(self._service) > self._max_tracked_lineages:
            self._service.popitem(last=False)

    def _finish_tag(self, lineage_key: str, qos_tier: QoSTier, prompt: int, cached: int, now: float) -> float:
        measured, estimated = self._decayed_service(lineage_key, now)
        # Charge forecast work at dispatch so a burst pays its share even if
        # no tokens have been reported yet. Actual usage can overtake the
        # forecast; adding both would charge the same prefill twice.
        return max(measured, estimated) + self._prefill_cost(prompt, cached) / DEFAULT_TIER_WEIGHTS[qos_tier]

    def enqueue(
        self,
        request_id: str,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        prompt_tokens: int,
        estimated_cached_tokens: int = 0,
        payload: Any = None,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        headers: Optional[Mapping[str, str]] = None,
        body: Optional[Mapping[str, Any]] = None,
        system_prefix_tokens: int = 0,
    ) -> QueuedQoSTicket:
        """Queue one ticket or raise QueueFullError if the current cap is exhausted."""
        lineage = self._resolve_lineage(
            tenant_id,
            session_lineage_id=session_lineage_id,
            session_hint=session_hint,
            prompt_token_ids=prompt_token_ids,
            headers=headers,
            body=body,
            system_prefix_tokens=system_prefix_tokens,
        )
        with self._lock:
            if request_id in self._queued or request_id in self._active:
                raise ValueError(f"request {request_id!r} is already tracked")
            rejection = self._queue_rejection(tenant_id, qos_tier, lineage)
            if rejection is not None:
                raise QueueFullError(rejection)
            now = self._clock()
            prompt, cached = self._token_counts(prompt_tokens, estimated_cached_tokens)
            ticket = QueuedQoSTicket(
                request_id, tenant_id, qos_tier, prompt, cached, now,
                self._finish_tag(lineage, qos_tier, prompt, cached, now),
                payload, lineage,
            )
            self._queued[request_id] = ticket
            self._queued_by_tenant[tenant_id] += 1
            return replace(ticket)

    def pop_next_runnable(
        self, *, active_slots_used: int, free_kv_pages: int,
    ) -> Optional[QueuedQoSTicket]:
        """Claim the best eligible request without blocking on an ineligible head."""
        with self._lock:
            if not self._queued:
                return None
            slots, pages = self._available(active_slots_used, free_kv_pages)
            now = self._clock()
            best: Optional[QueuedQoSTicket] = None
            best_key: Optional[tuple[int, float, float]] = None
            best_tag = 0.0
            best_pages = 0
            held = False
            for ticket in self._queued.values():
                needed = self._pages_needed(ticket.prompt_tokens, ticket.estimated_cached_tokens)
                reason = self._start_reason(ticket.tenant_id, ticket.qos_tier, slots, pages, needed)
                if reason != "ok":
                    held = held or reason == "reserved_headroom_hold"
                    continue
                lineage = ticket.session_lineage_id or f"{_normalize_tenant(ticket.tenant_id)}{_LINEAGE_SEP}default"
                tag = self._finish_tag(
                    lineage, ticket.qos_tier, ticket.prompt_tokens,
                    ticket.estimated_cached_tokens, now,
                )
                if (
                    ticket.qos_tier != "interactive"
                    and now - ticket.enqueued_at > self.starvation_boost_after_s
                ):
                    key = (0, ticket.enqueued_at, tag)
                else:
                    key = (_TIER_PRIORITY[ticket.qos_tier], tag, ticket.enqueued_at)
                if best_key is None or key < best_key:
                    best, best_key, best_tag, best_pages = ticket, key, tag, needed
            self._headroom_holds += int(held)
            if best is None:
                return None

            request_id, tenant_id = best.request_id, best.tenant_id
            lineage = best.session_lineage_id or f"{_normalize_tenant(tenant_id)}{_LINEAGE_SEP}default"
            self._queued.pop(request_id)
            self._decrement(self._queued_by_tenant, tenant_id)
            self._active[request_id] = (tenant_id, best.qos_tier)
            self._active_by_tenant[tenant_id] += 1
            self._active_lineage[request_id] = lineage
            self._active_by_lineage[lineage] += 1
            self._claimed_pages[request_id] = best_pages
            measured, _ = self._decayed_service(lineage, now)
            self._record_service(lineage, now, measured, best_tag)
            best.virtual_finish_tag = best_tag
            return best

    @staticmethod
    def _decrement(counts: Counter[str], key: str) -> None:
        counts[key] -= 1
        if counts[key] <= 0:
            counts.pop(key, None)

    def on_request_started(
        self,
        request_id: str,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        headers: Optional[Mapping[str, str]] = None,
        body: Optional[Mapping[str, Any]] = None,
        system_prefix_tokens: int = 0,
    ) -> None:
        """Acknowledge a dispatch claim or record a started direct admission."""
        with self._lock:
            owner = (tenant_id, qos_tier)
            active = self._active.get(request_id)
            if active is None:
                if request_id in self._queued:
                    raise ValueError(f"request {request_id!r} has not been dispatched")
                lineage = self._resolve_lineage(
                    tenant_id,
                    session_lineage_id=session_lineage_id,
                    session_hint=session_hint,
                    prompt_token_ids=prompt_token_ids,
                    headers=headers,
                    body=body,
                    system_prefix_tokens=system_prefix_tokens,
                )
                self._active[request_id] = owner
                self._active_by_tenant[tenant_id] += 1
                self._active_lineage[request_id] = lineage
                self._active_by_lineage[lineage] += 1
            elif active != owner:
                raise ValueError(f"request {request_id!r} has a different owner or tier")
            self._claimed_pages.pop(request_id, None)

    def on_tokens_served(
        self,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        uncached_prefill_tokens: int = 0,
        cached_prefill_tokens: int = 0,
        decode_tokens: int = 0,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """Record actual hardware-weighted work and accrue lineage-scoped service."""
        cost = (
            max(0, uncached_prefill_tokens) * UNCACHED_PREFILL_WEIGHT
            + max(0, cached_prefill_tokens) * CACHED_PREFILL_WEIGHT
            + max(0, decode_tokens) * DECODE_WEIGHT
        )
        if not cost:
            return
        with self._lock:
            lineage: Optional[str] = None
            if request_id is not None:
                active = self._active.get(request_id)
                if active is not None and active[0] == tenant_id:
                    lineage = self._active_lineage.get(request_id)
            if lineage is None:
                lineage = self._resolve_lineage(
                    tenant_id,
                    session_lineage_id=session_lineage_id,
                    session_hint=session_hint,
                )
            now = self._clock()
            measured, estimated = self._decayed_service(lineage, now)
            measured += cost / DEFAULT_TIER_WEIGHTS[qos_tier]
            self._record_service(lineage, now, measured, estimated)
            self._total_weighted_virtual_tokens_served += cost

    def on_request_finished(self, request_id: str, tenant_id: str) -> None:
        """Release the active slot and any unacknowledged page claim."""
        with self._lock:
            active = self._active.get(request_id)
            if active is not None and active[0] == tenant_id:
                self._active.pop(request_id)
                self._decrement(self._active_by_tenant, tenant_id)
                lineage = self._active_lineage.pop(request_id, None)
                if lineage is not None:
                    self._decrement(self._active_by_lineage, lineage)
                self._claimed_pages.pop(request_id, None)

    def lineage_service(
        self,
        tenant_id: str,
        *,
        session_lineage_id: Optional[str] = None,
        session_hint: Optional[str] = None,
    ) -> float:
        """Return decayed cumulative service for `(verified_tenant_id, session_lineage_id)`."""
        lineage = self._resolve_lineage(
            tenant_id,
            session_lineage_id=session_lineage_id,
            session_hint=session_hint,
        )
        with self._lock:
            now = self._clock()
            measured, estimated = self._decayed_service(lineage, now)
            return max(measured, estimated)

    def jains_fairness_index(self) -> float:
        """Compute Jain's fairness index across active/tracked session lineages."""
        with self._lock:
            now = self._clock()
            values = [
                max(*self._decayed_service(lineage, now))
                for lineage in self._service
            ]
            return compute_jains_fairness_index(values)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            active_by_tier = dict.fromkeys(_TIER_PRIORITY, 0)
            queued_by_tier = dict.fromkeys(_TIER_PRIORITY, 0)
            for _, tier in self._active.values():
                active_by_tier[tier] += 1
            queued_lineages: set[str] = set()
            for ticket in self._queued.values():
                queued_by_tier[ticket.qos_tier] += 1
                if ticket.session_lineage_id:
                    queued_lineages.add(ticket.session_lineage_id)
            decayed_values = [
                max(*self._decayed_service(lineage, now))
                for lineage in self._service
            ]
            return {
                "active_by_tier": active_by_tier,
                "active_by_tenant": dict(self._active_by_tenant),
                "queued_by_tier": queued_by_tier,
                "queued_by_tenant": dict(self._queued_by_tenant),
                "headroom_holds": self._headroom_holds,
                "rejections_429": self._rejections_429,
                "total_weighted_virtual_tokens_served": self._total_weighted_virtual_tokens_served,
                "active_lineages": len(self._active_by_lineage),
                "queued_lineages": len(queued_lineages),
                "tracked_lineages": len(self._service),
                "lineage_jains_fairness_index": compute_jains_fairness_index(decayed_values),
            }
