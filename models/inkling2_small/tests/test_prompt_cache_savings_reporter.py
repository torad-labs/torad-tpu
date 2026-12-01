"""Verify token accounting, usage payloads, and tenant savings attribution."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import prompt_cache_savings_reporter as savings


@pytest.mark.parametrize(
    ("total", "matched", "parking", "breakpoint", "expected"),
    [
        (1_300, 100, False, False, (100, 924, 276)),
        (1_300, 1_050, False, False, (1_050, 0, 250)),
        (1_300, 100, False, True, (100, 1_200, 0)),
        (1_300, 100, True, False, (100, 1_200, 0)),
        (1_023, -3, False, False, (0, 0, 1_023)),
        (1_024, 0, False, False, (0, 1_024, 0)),
        (1_025, 50_000, False, False, (1_025, 0, 0)),
        (0, 5, True, True, (0, 0, 0)),
    ],
)
def test_reads_creations_and_uncached_tokens_partition_the_prompt(total, matched, parking, breakpoint, expected):
    attr = savings.compute_prompt_cache_attribution(
        total, matched_cached_tokens=matched, turn_parking_enabled=parking,
        has_ephemeral_breakpoint=breakpoint, prefill_toks_per_ms=10,
    )
    assert attr.total_prompt_tokens == total
    assert (attr.cached_read_tokens, attr.cache_creation_tokens, attr.uncached_input_tokens) == expected
    assert attr.estimated_prefill_ms_saved == expected[0] / 10
    assert attr.hit_source == ("prefix_page" if expected[0] else "cold")


def test_partitions_remain_exact_across_alignment_boundaries_and_larger_counts():
    for size, delta, (parking, breakpoint) in product(
        (1, 3, 1024, 4096, 2**54), range(-1, 2), product((False, True), repeat=2)
    ):
        total = size * 2 + delta
        for matched in (-1, 0, size - 1, size, total - 1, total + 1):
            attr = savings.compute_prompt_cache_attribution(
                total, matched_cached_tokens=matched, page_size=size,
                turn_parking_enabled=parking, has_ephemeral_breakpoint=breakpoint,
            )
            buckets = (attr.cached_read_tokens, attr.cache_creation_tokens, attr.uncached_input_tokens)
            assert min(buckets) >= 0 and sum(buckets) == total
            assert attr.cached_read_tokens == min(total, max(0, matched))


@pytest.mark.parametrize(
    ("source", "canonical"),
    [
        ("pinned_system", "pinned_system"),
        ("parked_turn", "parked_turn"),
        ("radix_subpage", "radix_subpage"),
        ("tier2_host_ddr5", "tier2_host_ddr5"),
        ("tier3_nvme", "tier3_nvme"),
        ("prefix_page", "prefix_page"),
        ("pinned_subpage", "pinned_system"),
        ("page_prefix", "prefix_page"),
    ],
)
def test_concrete_hit_source_is_preserved_for_reads_but_not_misses(source, canonical):
    assert savings.compute_prompt_cache_attribution(
        128, matched_cached_tokens=12, hit_source=source
    ).hit_source == canonical
    assert savings.compute_prompt_cache_attribution(128, hit_source=source).hit_source == "cold"


def test_usage_formatters_report_the_same_prompt_under_each_protocol():
    attr = savings.compute_prompt_cache_attribution(
        2_300, matched_cached_tokens=1_000, turn_parking_enabled=False,
        hit_source="tier3_nvme",
    )
    openai = savings.format_openai_usage_dict(attr, 16, reasoning_tokens=3)
    anthropic = savings.format_anthropic_usage_dict(attr, 16)

    assert openai == {
        "prompt_tokens": 2_300,
        "completion_tokens": 16,
        "total_tokens": 2_316,
        "prompt_tokens_details": {"cached_tokens": 1_000},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    assert anthropic == {
        "input_tokens": 252,
        "cache_creation_input_tokens": 1_048,
        "cache_read_input_tokens": 1_000,
        "output_tokens": 16,
    }
    assert sum(anthropic[name] for name in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"
    )) == openai["prompt_tokens"]


def test_invalid_configuration_or_inconsistent_counts_are_not_reported():
    for params in (
        {"total_prompt_tokens": -1},
        {"page_size": 0},
        {"prefill_toks_per_ms": float("nan")},
        {"prefill_toks_per_ms": 0},
        {"hit_source": "unknown"},
        {"matched_cached_tokens": 1, "hit_source": "cold"},
    ):
        with pytest.raises(ValueError):
            savings.compute_prompt_cache_attribution(**({"total_prompt_tokens": 10} | params))
    with pytest.raises(ValueError):
        savings.PromptCacheHitAttribution(10, 8, 4, 0, "prefix_page", 1.0)


def test_ledger_uses_token_weighted_hit_rate_and_preserves_per_tier_savings():
    ledger = savings.PromptCacheSavingsLedgerV3()
    hot = savings.compute_prompt_cache_attribution(
        100, matched_cached_tokens=80, hit_source="pinned_system", prefill_toks_per_ms=10
    )
    tail = savings.compute_prompt_cache_attribution(
        400, matched_cached_tokens=120, hit_source="radix_subpage", prefill_toks_per_ms=20
    )
    cold = savings.compute_prompt_cache_attribution(100, turn_parking_enabled=False)

    ledger.record("alice", hot)
    ledger.record("alice", cold)
    ledger.record("bob", tail)

    alice = ledger.tenant_report("alice")
    assert alice["total_prompt_tokens"] == 200
    assert alice["cached_read_tokens"] == 80
    assert alice["cache_creation_tokens"] == 20
    assert alice["uncached_input_tokens"] == 100
    assert alice["hit_rate"] == pytest.approx(0.4)
    assert alice["total_prefill_ms_saved"] == 8.0
    assert alice["by_hit_source"]["cold"]["total_prompt_tokens"] == 100

    fleet = ledger.stats()
    assert fleet["tenant_count"] == 2
    assert fleet["total_prompt_tokens"] == 600
    assert fleet["cached_read_tokens"] == 200
    assert fleet["cache_creation_tokens"] == 300
    assert fleet["hit_rate"] == pytest.approx(1 / 3)
    assert fleet["total_prefill_ms_saved"] == 14.0
    assert fleet["by_hit_source"]["radix_subpage"]["total_prefill_ms_saved"] == 6.0
    assert fleet["by_hit_source"]["pinned_system"]["cached_read_tokens"] == 80


def test_lru_eviction_retains_fleet_totals_and_does_not_leak_snapshot_references():
    ledger = savings.PromptCacheSavingsLedgerV3(max_tenants=2)
    attr = savings.compute_prompt_cache_attribution(12, matched_cached_tokens=6)
    ledger.record("a", attr)
    ledger.record("b", attr)
    snapshot = ledger.tenant_report("a")  # Access makes a most recent.
    snapshot["by_hit_source"]["prefix_page"]["cached_read_tokens"] = -1
    ledger.record("c", attr)

    assert ledger.tenant_report("b")["total_prompt_tokens"] == 0
    assert ledger.tenant_report("a")["by_hit_source"]["prefix_page"]["cached_read_tokens"] == 6
    assert ledger.stats()["tenant_count"] == 2
    assert ledger.stats()["cached_read_tokens"] == 18
    assert ledger.tenant_report("missing")["hit_rate"] == 0
    assert ledger.stats()["tenant_count"] == 2


def test_parallel_writes_count_each_request_once_at_tenant_and_fleet_level():
    ledger = savings.PromptCacheSavingsLedgerV3()
    attr = savings.compute_prompt_cache_attribution(
        100, matched_cached_tokens=40, hit_source="tier2_host_ddr5", prefill_toks_per_ms=10
    )
    tenants = [f"tenant-{n}" for n in range(5)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda tenant: ledger.record(tenant, attr), tenants * 100))
    assert ledger.stats()["total_prompt_tokens"] == 50_000
    assert ledger.stats()["total_prefill_ms_saved"] == 2_000
    assert all(ledger.tenant_report(tenant)["cached_read_tokens"] == 4_000 for tenant in tenants)


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(savings.__file__).name
    shutil.copyfile(savings.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
