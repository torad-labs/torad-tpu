"""Account for reusable prompt tokens and report which cache tier served them."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from math import isfinite
from operator import index
from threading import Lock
from typing import Any


_HIT_SOURCES = frozenset({
    "cold", "pinned_system", "parked_turn", "radix_subpage",
    "tier2_host_ddr5", "tier3_nvme", "prefix_page",
})
_SOURCE_ALIASES = {
    "miss": "cold",
    "pinned_subpage": "pinned_system",
    "page_prefix": "prefix_page",
}


def _nonnegative_int(value: int, name: str) -> int:
    value = index(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class PromptCacheHitAttribution:
    """A prompt split into read, created, and uncached tokens without overlap."""

    total_prompt_tokens: int
    cached_read_tokens: int
    cache_creation_tokens: int
    uncached_input_tokens: int
    hit_source: str
    estimated_prefill_ms_saved: float

    def __post_init__(self) -> None:
        counts = (self.cached_read_tokens, self.cache_creation_tokens, self.uncached_input_tokens)
        if any(not isinstance(n, int) or n < 0 for n in (*counts, self.total_prompt_tokens)):
            raise ValueError("prompt token counts must be non-negative integers")
        if sum(counts) != self.total_prompt_tokens:
            raise ValueError("prompt token counts must partition the total")
        if self.hit_source not in _HIT_SOURCES or (self.hit_source == "cold") != (not self.cached_read_tokens):
            raise ValueError("hit_source must agree with whether tokens were read")
        if not isfinite(self.estimated_prefill_ms_saved) or self.estimated_prefill_ms_saved < 0:
            raise ValueError("estimated_prefill_ms_saved must be finite and non-negative")


def compute_prompt_cache_attribution(
    total_prompt_tokens: int,
    *,
    matched_cached_tokens: int = 0,
    page_size: int = 1024,
    has_ephemeral_breakpoint: bool = False,
    turn_parking_enabled: bool = True,
    hit_source: str | None = None,
    prefill_toks_per_ms: float = 38.0,
) -> PromptCacheHitAttribution:
    """Split the prompt at the reusable boundary; estimate avoided cold prefill.

    The time estimate credits reads, not newly created entries, and does not
    subtract any time spent transferring the cached payload.
    """
    total = _nonnegative_int(total_prompt_tokens, "total_prompt_tokens")
    size = index(page_size)
    if size <= 0:
        raise ValueError("page_size must be positive")
    rate = float(prefill_toks_per_ms)
    if not isfinite(rate) or rate <= 0:
        raise ValueError("prefill_toks_per_ms must be finite and positive")

    cached = min(total, max(0, index(matched_cached_tokens)))
    reusable_end = total if turn_parking_enabled or has_ephemeral_breakpoint else (total // size) * size
    created = max(0, reusable_end - cached)
    source = "prefix_page" if hit_source is None else _SOURCE_ALIASES.get(hit_source, hit_source)
    if source not in _HIT_SOURCES:
        raise ValueError(f"unknown cache hit source: {source!r}")

    return PromptCacheHitAttribution(
        total_prompt_tokens=total,
        cached_read_tokens=cached,
        cache_creation_tokens=created,
        uncached_input_tokens=total - cached - created,
        hit_source=source if cached else "cold",
        estimated_prefill_ms_saved=cached / rate,
    )


def format_openai_usage_dict(
    attr: PromptCacheHitAttribution, completion_tokens: int, *, reasoning_tokens: int = 0
) -> dict[str, Any]:
    """Format OpenAI usage, where completion tokens already include reasoning."""
    completion_tokens = _nonnegative_int(completion_tokens, "completion_tokens")
    reasoning_tokens = _nonnegative_int(reasoning_tokens, "reasoning_tokens")
    if reasoning_tokens > completion_tokens:
        raise ValueError("reasoning_tokens cannot exceed completion_tokens")
    return {
        "prompt_tokens": attr.total_prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": attr.total_prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": attr.cached_read_tokens},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


def format_anthropic_usage_dict(attr: PromptCacheHitAttribution, output_tokens: int) -> dict[str, int]:
    """Format Anthropic usage, whose input_tokens count excludes cache activity."""
    return {
        "input_tokens": attr.uncached_input_tokens,
        "cache_creation_input_tokens": attr.cache_creation_tokens,
        "cache_read_input_tokens": attr.cached_read_tokens,
        "output_tokens": _nonnegative_int(output_tokens, "output_tokens"),
    }


@dataclass
class _Totals:
    prompt: int = 0
    cached: int = 0
    created: int = 0
    prefill_ms: float = 0.0

    def add(self, attr: PromptCacheHitAttribution) -> None:
        self.prompt += attr.total_prompt_tokens
        self.cached += attr.cached_read_tokens
        self.created += attr.cache_creation_tokens
        self.prefill_ms += attr.estimated_prefill_ms_saved

    def report(self) -> dict[str, int | float]:
        return {
            "total_prompt_tokens": self.prompt,
            "cached_read_tokens": self.cached,
            "cache_creation_tokens": self.created,
            "uncached_input_tokens": self.prompt - self.cached - self.created,
            "hit_rate": self.cached / self.prompt if self.prompt else 0.0,
            "total_prefill_ms_saved": self.prefill_ms,
        }


class _SavingsBucket:
    def __init__(self) -> None:
        self.total = _Totals()
        self.sources: dict[str, _Totals] = defaultdict(_Totals)

    def add(self, attr: PromptCacheHitAttribution) -> None:
        self.total.add(attr)
        self.sources[attr.hit_source].add(attr)

    def report(self) -> dict[str, Any]:
        return {
            **self.total.report(),
            "by_hit_source": {source: totals.report() for source, totals in sorted(self.sources.items())},
        }


class PromptCacheSavingsLedgerV3:
    """Keep lifetime fleet totals and LRU-bounded per-tenant totals.

    Hit rate is the share of prompt tokens served from cache, not the share
    of requests with a hit. Tenant reads and writes refresh LRU position.
    """

    def __init__(self, max_tenants: int = 512) -> None:
        self._max_tenants = index(max_tenants)
        if self._max_tenants <= 0:
            raise ValueError("max_tenants must be positive")
        self._tenants: OrderedDict[str, _SavingsBucket] = OrderedDict()
        self._fleet = _SavingsBucket()
        self._lock = Lock()

    def record(self, tenant_id: str, attr: PromptCacheHitAttribution) -> None:
        """Add one completed prompt to its tenant and fleet totals atomically."""
        with self._lock:
            bucket = self._tenants.get(tenant_id)
            if bucket is None:
                if len(self._tenants) == self._max_tenants:
                    self._tenants.popitem(last=False)
                bucket = self._tenants[tenant_id] = _SavingsBucket()
            self._tenants.move_to_end(tenant_id)
            bucket.add(attr)
            self._fleet.add(attr)

    def tenant_report(self, tenant_id: str) -> dict[str, Any]:
        """Return a detached report; unknown tenants have no recorded activity."""
        with self._lock:
            bucket = self._tenants.get(tenant_id)
            if bucket is None:
                return _SavingsBucket().report()
            self._tenants.move_to_end(tenant_id)
            return bucket.report()

    def stats(self) -> dict[str, Any]:
        """Return a detached fleet report, including activity of evicted tenants."""
        with self._lock:
            return {
                "tenant_count": len(self._tenants),
                "max_tenants": self._max_tenants,
                **self._fleet.report(),
            }
